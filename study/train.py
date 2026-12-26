"""Train the conditioner of one arm in front of a frozen language model, then evaluate it.

    python -m study.train --arm nsfw_hidden --lm Qwen/Qwen3-4B --feats /data/feats --out /data/runs/gate

The order of training examples depends only on the seed, so all arms of a seed see the same images and captions
in the same order.  Writes ``<out>/<arm>_s<seed>/result.json`` (scores, settings, loss curve) and
``gens_<split>.json`` (one greedy caption per image).  A run that is interrupted resumes from its last checkpoint.

With ``--task vqa --vqa <dir>`` the same arm answers VQAv2 questions instead: every pass visits each training image
once with one of its questions, the run goes to ``<out>/<arm>_vqa_s<seed>/`` and ``gens_<split>.json`` holds one
greedy answer per evaluation question with its VQA accuracy.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch

from .arms import ARMS, Arm, derangement, facts_text, reducer
from .coco import Image, load_split
from concurrent.futures import ThreadPoolExecutor

from PIL import Image as PILImage

from . import revision
from .extract import NETS, pick_device, preprocess
from .model import BridgedLM, Conditioner
from .domain import describe, label_match, load_answers
from .vqa import ANNOTATORS, EVAL_PER_IMAGE, Question, accuracy, instruction, load_vqa


DTYPES = {"auto": None, "float32": torch.float32, "bfloat16": torch.bfloat16}
MAX_NEW_TOKENS = {"caption": 30, "vqa": 8, "domain": 8}     # longest greedy reply of each task unless --max_new_tokens is given


@dataclass
class SplitData:
    images: list[Image]
    cap_ids: list[list[list[int]]]            # per image, per caption (or per answer to a question), token ids
    vector: torch.Tensor | None                # (N, width) on the device
    grid: np.ndarray | None                    # (N, tokens, width), memory-mapped
    post: list[list[int]] | None               # per image, token ids after the soft tokens (None with questions)
    source: np.ndarray                         # image i reads the expert's state of image source[i]
    images_root: str | None = None             # set in arms whose encoder reads the pixels
    questions: list[list[Question]] | None = None   # question answering: per image, its questions
    facts: list[str] | None = None             # per image, the expert's outputs as text ('' in arms that give none)

    def __len__(self) -> int:
        return len(self.images)


def load_data(arm: Arm, lm: BridgedLM, feats: str, split: str, limit: int | None, seed: int, shuffled: bool | None = None,
              images_root: str | None = None, vqa_root: str | None = None, domain: bool = False) -> SplitData:
    """Captions and expert features of a split, aligned by image id.

    With ``vqa_root`` the replies are answers to questions about the images instead of captions: all questions of
    the training images, and of the other splits ``EVAL_PER_IMAGE`` per image (the same ones whatever the seed).
    With ``domain`` the stored directory is one of ``study.domain``: its images, one fixed question, the label as
    the answer.
    """
    with open(os.path.join(feats, f"{split}_ids.json")) as f:
        ids = json.load(f)
    questions = None
    if domain:
        answered, answers = load_answers(feats, split)
        if answered != ids:
            raise ValueError(f"{split}: stored answers are for other images")
        by_id = {i: Image(i, "", "", (a,)) for i, a in zip(ids, answers)}
        question = describe(feats)["question"]
    else:
        by_id = {im.cocoid: im for im in load_split(split)}
    if any(i not in by_id for i in ids):
        raise ValueError(f"{split}: stored features are for images that are not in the split")
    n = len(ids) if limit is None else min(limit, len(ids))
    images = [by_id[i] for i in ids[:n]]
    if domain:
        questions = [[Question(im.cocoid, im.cocoid, question, im.captions[0], im.captions * ANNOTATORS)] for im in images]
    if vqa_root is not None:
        asked: dict[int, list[Question]] = {}
        for q in load_vqa(split, vqa_root, per_image=None if split == "train" else EVAL_PER_IMAGE):
            asked.setdefault(q.image_id, []).append(q)
        if any(i not in asked for i in ids[:n]):
            raise ValueError(f"{split}: stored features are for images without a question")
        questions = [asked[i] for i in ids[:n]]
    replies = [im.captions for im in images] if questions is None else [[q.answer for q in qs] for qs in questions]
    flat = lm.caption_ids([r for rs in replies for r in rs])
    cap_ids, k = [], 0
    for rs in replies:
        cap_ids.append(flat[k:k + len(rs)])
        k += len(rs)

    def feature(net: str, kind: str, mmap: bool = False) -> np.ndarray:
        arr = np.load(os.path.join(feats, net, f"{split}_{kind}.npy"), mmap_mode="r")
        if arr.shape[0] != len(ids):
            raise ValueError(f"{net}/{split}_{kind}: {arr.shape[0]} rows for {len(ids)} images")
        return arr if mmap else np.asarray(arr[:n], dtype=np.float32)

    vector = grid = None
    if arm.vector is not None:
        values = feature(*arm.vector)
        if arm.reduce is not None:                                # fitted on all training vectors, whatever the split or limit
            train_all = np.load(os.path.join(feats, arm.vector[0], f"train_{arm.vector[1]}.npy"), mmap_mode="r")
            values = reducer(*arm.reduce, train_all, arm.draw)(values)
        vector = torch.from_numpy(values).to(lm.device)
    if arm.grid is not None:
        grid = feature(arm.grid, "grid", mmap=True)
    facts = [""] * n
    if arm.text is not None:
        with open(os.path.join(feats, arm.text, "meta.json")) as f:
            id2label = {int(key): v for key, v in json.load(f)["head"]["id2label"].items()}
        facts = [facts_text(z, id2label, arm.text_top_k, arm.text_digits) for z in feature(arm.text, "z")]
    post = [lm.post_ids(f) for f in facts] if questions is None else None    # a question's prompt is built per batch
    use_shuffle = arm.shuffle if shuffled is None else shuffled
    source = derangement(n, seed) if use_shuffle else np.arange(n)
    if arm.pixels is not None and not images_root:
        raise ValueError("this arm reads the pixels: pass --images")
    return SplitData(images, cap_ids, vector, grid, post, source, images_root if arm.pixels is not None else None,
                     questions, facts)


def make_encoder(kind: str):
    """A trainable ViT-B/16 without a head: fresh weights ('scratch') or the public encoder ('in21k')."""
    from transformers import ViTConfig, ViTModel

    repo = NETS["in21k"]["repo"]
    if kind == "scratch":
        return ViTModel(ViTConfig.from_pretrained(repo, revision=revision(repo)), add_pooling_layer=False)
    if kind == "in21k":
        # Plain PyTorch layers, as in the encoder built from fresh weights: the hub's training kernels would need a
        # download, and the jobs run offline.  Older transformers have no such option.
        plain = {"use_kernels": False} if hasattr(ViTModel, "set_use_kernels") else {}
        return ViTModel.from_pretrained(repo, revision=revision(repo), use_safetensors=True, add_pooling_layer=False, **plain)
    raise ValueError(f"unknown encoder {kind!r}")


def make_conditioner(arm: Arm, lm: BridgedLM, train: SplitData, m: int, hidden: int, seed: int) -> Conditioner:
    torch.manual_seed(seed)
    kw = {}
    if arm.pixels is not None:                                    # its pooled state is already layer-normalised
        encoder = make_encoder(arm.pixels)
        kw.update(encoder=encoder, in_dim=encoder.config.hidden_size)
    if train.vector is not None:
        kw.update(in_dim=train.vector.shape[1], in_mean=train.vector.mean(0), in_std=train.vector.std(0))
    if train.grid is not None:
        kw.update(grid_dim=train.grid.shape[-1])
    return Conditioner(lm.d, lm.prefix_init(m), lm.emb_rms, hidden=hidden, **kw).to(lm.device)


def soft_tokens(cond: Conditioner, data: SplitData, idx: np.ndarray, device: torch.device) -> torch.Tensor:
    src = data.source[idx]
    x = data.vector[torch.as_tensor(src, device=device)] if data.vector is not None else None
    grid = torch.from_numpy(np.asarray(data.grid[src], dtype=np.float32)).to(device) if data.grid is not None else None
    pixels = load_pixels([data.images[i] for i in src], data.images_root).to(device) if data.images_root else None
    return cond(len(idx), x=x, grid=grid, pixels=pixels)


def prompts(lm: BridgedLM, data: SplitData, idx, picks) -> list[list[int]]:
    """Token ids after the soft tokens for a batch: image ``idx[j]`` with its reply number ``picks[j]``."""
    if data.questions is None:
        return [data.post[i] for i in idx]
    return [lm.post_ids(data.facts[i], instruction(data.questions[i][c].question)) for i, c in zip(idx, picks)]


_DECODERS = ThreadPoolExecutor(8)


def load_pixels(images: list[Image], root: str) -> torch.Tensor:
    """Decode and preprocess a batch of images (the same preprocessing as for the frozen networks)."""
    def one(im: Image) -> torch.Tensor:
        with PILImage.open(os.path.join(root, im.relpath)) as f:
            return preprocess(f)
    return torch.stack(list(_DECODERS.map(one, images)))


def epoch_order(n: int, seed: int, epoch: int) -> tuple[np.ndarray, np.ndarray]:
    """Image order and a caption draw for one epoch; a function of (n, seed, epoch) only."""
    rs = np.random.RandomState([seed, epoch])
    return rs.permutation(n), rs.randint(0, 2 ** 31 - 1, size=n)


def lr_at(step: int, total: int, base: float, warmup_frac: float = 0.03) -> float:
    """Linear warm-up, then cosine decay to zero."""
    warm = max(1, int(round(warmup_frac * total)))
    if step < warm:
        return base * (step + 1) / warm
    return base * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


@torch.no_grad()
def evaluate(lm: BridgedLM, cond: Conditioner, data: SplitData, batch: int, max_new_tokens: int) -> tuple[dict, dict[int, str]]:
    """Likelihood of every reference caption, and one greedy caption per image."""
    cond.eval()
    n = len(data)
    pairs = [(i, c) for i in range(n) for c in range(len(data.cap_ids[i]))]
    nll_sum, tok_sum, caps_n = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(0, len(pairs), batch):
        chunk = pairs[k:k + batch]
        idx = np.array([i for i, _ in chunk])
        nll, ntok = lm.nll(soft_tokens(cond, data, idx, lm.device), [data.post[i] for i in idx], [data.cap_ids[i][c] for i, c in chunk])
        np.add.at(nll_sum, idx, nll.cpu().double().numpy())    # to the CPU first: Apple GPUs have no float64
        np.add.at(tok_sum, idx, ntok.cpu().numpy())
        np.add.at(caps_n, idx, 1)
    gens: dict[int, str] = {}
    for k in range(0, n, batch):
        idx = np.arange(k, min(n, k + batch))
        out = lm.generate(soft_tokens(cond, data, idx, lm.device), [data.post[i] for i in idx], max_new_tokens)
        gens.update({data.images[i].cocoid: text for i, text in zip(idx, out)})
    scores = {"images": n, "captions": int(caps_n.sum()), "tokens": int(tok_sum.sum()),
              "nll_per_caption": float(nll_sum.sum() / caps_n.sum()), "nll_per_token": float(nll_sum.sum() / tok_sum.sum()),
              "nll_per_caption_by_image": [float(v) for v in nll_sum / caps_n]}
    return scores, gens


@torch.no_grad()
def evaluate_vqa(lm: BridgedLM, cond: Conditioner, data: SplitData, batch: int, max_new_tokens: int, score=accuracy) -> tuple[dict, list[dict]]:
    """Likelihood of the most common answer to every question, and one greedy answer per question with its accuracy
    (``score``: the VQA accuracy against ten human answers, or an exact match with the label of a domain task)."""
    cond.eval()
    pairs = [(i, c) for i in range(len(data)) for c in range(len(data.questions[i]))]
    nll_all, tok_sum, gens = [], 0, []
    for k in range(0, len(pairs), batch):
        chunk = pairs[k:k + batch]
        idx, picks = np.array([i for i, _ in chunk]), [c for _, c in chunk]
        soft, post = soft_tokens(cond, data, idx, lm.device), prompts(lm, data, idx, picks)
        nll, ntok = lm.nll(soft, post, [data.cap_ids[i][c] for i, c in chunk])
        nll_all.extend(nll.cpu().double().tolist())               # to the CPU first: Apple GPUs have no float64
        tok_sum += int(ntok.sum())
        for (i, c), text in zip(chunk, lm.generate(soft, post, max_new_tokens)):
            q = data.questions[i][c]
            gens.append({"question_id": q.question_id, "image_id": q.image_id, "answer": text, "accuracy": score(text, q.answers)})
    scores = {"images": len(data), "questions": len(pairs), "tokens": tok_sum,
              "accuracy": 100.0 * float(np.mean([g["accuracy"] for g in gens])),
              "nll_per_answer": float(np.sum(nll_all) / len(pairs)), "nll_per_token": float(np.sum(nll_all) / tok_sum),
              "nll_per_answer_by_question": nll_all}
    return scores, gens


def atomic_json(obj, path: str) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def parse_eval(spec: list[str]) -> list[tuple[str, int | None]]:
    out = []
    for s in spec:
        name, _, n = s.partition(":")
        out.append((name, int(n) if n else None))
    return out


def run(args: argparse.Namespace, lm: BridgedLM | None = None) -> dict | None:
    """Train and evaluate one arm.  Returns the result (None for a throughput benchmark)."""
    arm = ARMS[args.arm]
    task = getattr(args, "task", "caption")                       # argument sets from before the second task have none
    if task not in MAX_NEW_TOKENS:
        raise ValueError(f"unknown task {task!r}; expected one of {sorted(MAX_NEW_TOKENS)}")
    vqa_root = args.vqa if task == "vqa" else None
    if task == "vqa" and not vqa_root:
        raise ValueError("question answering reads the VQAv2 files: pass --vqa")
    domain = task == "domain"
    max_new_tokens = MAX_NEW_TOKENS[task] if args.max_new_tokens is None else args.max_new_tokens
    suffix = {"caption": "", "vqa": "_vqa", "domain": "_own"}[task]
    run_dir = os.path.join(args.out, f"{args.arm}{'_lora' if args.lora else ''}{suffix}_s{args.seed}")
    result_path = os.path.join(run_dir, "result.json")
    if os.path.exists(result_path) and not args.force and not args.bench:
        with open(result_path) as f:
            print(f"{run_dir}: already finished", flush=True)
            return json.load(f)
    os.makedirs(run_dir, exist_ok=True)
    device = pick_device(args.device)
    lm = lm or BridgedLM(args.lm, device, dtype=DTYPES[args.dtype], lora_rank=args.lora)
    if bool(args.lora) != bool(len(lm.lora)):
        raise ValueError("the language model's adapters do not match --lora")
    log_file = open(os.path.join(run_dir, "log.txt"), "a")

    def log(*a) -> None:
        line = " ".join(str(x) for x in a)
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    train = load_data(arm, lm, args.feats, "train", args.limit_train, args.seed, images_root=args.images, vqa_root=vqa_root, domain=domain)
    cond = make_conditioner(arm, lm, train, args.m, args.hidden, args.seed)
    params = [p for p in cond.parameters() if p.requires_grad] + list(lm.lora)
    encoder_params = list(cond.encoder.parameters()) if cond.encoder is not None else []
    own = [p for n, p in cond.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": own, "base": args.lr}, {"params": list(lm.lora), "base": args.lora_lr},
                             {"params": encoder_params, "base": args.enc_lr}], lr=args.lr, weight_decay=0.0)
    steps_per_epoch = len(train) // args.bs
    if steps_per_epoch < 1:
        raise ValueError(f"{len(train)} training images are fewer than one batch of {args.bs}")
    total = args.bench or getattr(args, "steps", None) or int(round(args.epochs * steps_per_epoch))
    step, curve, seen_s = 0, [], 0.0
    ckpt_path = os.path.join(run_dir, "ckpt.pt")
    if os.path.exists(ckpt_path) and not args.force and not args.bench:
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        cond.load_state_dict(state["cond"])
        lm.lora.load_state_dict(state["lora"])
        opt.load_state_dict(state["opt"])
        step, curve, seen_s = state["step"], state["curve"], state["seconds"]
        log(f"resumed at step {step}")
    log(f"arm {args.arm} | lm {args.lm} | device {device} | train images {len(train)} | steps {total} | "
        f"trained parameters {sum(p.numel() for p in params):,} | soft tokens {cond.n_soft(train.grid.shape[1] if train.grid is not None else 0)}")

    cond.train()
    t0, window, epoch_now, order = time.time(), [], -1, None
    accum = getattr(args, "accum", 1)
    if not 1 <= accum <= args.bs:
        raise ValueError("--accum must be between 1 and the batch size")
    while step < total:
        epoch, k = divmod(step, steps_per_epoch)
        if epoch != epoch_now:
            order, epoch_now = epoch_order(len(train), args.seed, epoch), epoch
        idx = order[0][k * args.bs:(k + 1) * args.bs]
        picks = [order[1][i] % len(train.cap_ids[i]) for i in idx]
        caps = [train.cap_ids[i][c] for i, c in zip(idx, picks)]
        for group in opt.param_groups:
            group["lr"] = lr_at(step, total, group["base"])
        opt.zero_grad(set_to_none=True)
        if accum == 1:
            nll, ntok = lm.nll(soft_tokens(cond, train, idx, device), prompts(lm, train, idx, picks), caps)
            loss = nll.sum() / ntok.sum()
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is not finite at step {step}")
            loss.backward()
        else:                                                      # the same batch in pieces: same gradient, less memory
            nll_sum, tokens = torch.zeros((), device=device), 0
            for part in np.array_split(np.arange(len(idx)), accum):
                sub, sub_picks = idx[part], [picks[j] for j in part]
                nll, ntok = lm.nll(soft_tokens(cond, train, sub, device), prompts(lm, train, sub, sub_picks), [caps[j] for j in part])
                nll.sum().backward()
                nll_sum, tokens = nll_sum + nll.sum().detach(), tokens + int(ntok.sum())
            loss = nll_sum / tokens
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is not finite at step {step}")
            for p in params:
                if p.grad is not None:
                    p.grad /= tokens
        torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        window.append(float(loss))
        step += 1
        if step % args.log_every == 0 or step == total:
            rate = len(window) * args.bs / (time.time() - t0)
            curve.append([step, float(np.mean(window))])
            log(f"step {step}/{total} loss {curve[-1][1]:.4f} lr {lr_at(step - 1, total, args.lr):.2e} {rate:.1f} examples/s")
            seen_s += time.time() - t0
            t0, window = time.time(), []
            if device.type == "mps":                               # Apple's allocator keeps a block per batch shape
                torch.mps.empty_cache()
        if not args.bench and (step % args.ckpt_every == 0) and step < total:
            torch.save({"cond": cond.state_dict(), "lora": lm.lora.state_dict(), "opt": opt.state_dict(), "step": step, "curve": curve, "seconds": seen_s}, ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)
    if args.bench:
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else float("nan")
        log(f"benchmark: {args.bench} steps of {args.bs}, peak GPU memory {peak:.1f} GiB")
        return None

    result = {"arm": args.arm + ("_lora" if args.lora else ""), "lm": args.lm, "seed": args.seed, "commit": os.environ.get("STUDY_COMMIT", ""),
              "settings": {k: getattr(args, k) for k in ("epochs", "bs", "lr", "m", "hidden", "clip", "limit_train", "max_new_tokens", "lora", "lora_lr", "enc_lr", "dtype")},
              "train_images": len(train), "steps": total, "trained_parameters": sum(p.numel() for p in params),
              "train_seconds": seen_s, "loss_curve": curve, "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device), "eval": {}}
    result["settings"]["max_new_tokens"] = max_new_tokens
    if accum > 1:
        result["settings"]["accum"] = accum
    if task != "caption":                                         # a caption result keeps the layout it always had
        result["task"] = task
    if domain:
        result["domain"] = describe(args.feats)["domain"]
    variants = [("", None)] + ([("_shuffled_at_test", True)] if args.eval_shuffled and (arm.vector or arm.grid) and not arm.shuffle else [])
    for split, limit in parse_eval(args.eval):
        for suffix, shuffled in variants:
            data = load_data(arm, lm, args.feats, split, limit, args.seed, shuffled, images_root=args.images, vqa_root=vqa_root, domain=domain)
            if task in ("vqa", "domain"):
                scores, gens = evaluate_vqa(lm, cond, data, args.eval_bs, max_new_tokens, label_match if domain else accuracy)
                summary = f"{scores['questions']} questions, accuracy {scores['accuracy']:.2f}, nll per answer {scores['nll_per_answer']:.3f}"
            else:
                scores, captions = evaluate(lm, cond, data, args.eval_bs, max_new_tokens)
                gens = {str(k): v for k, v in captions.items()}
                summary = f"{scores['images']} images, nll per caption {scores['nll_per_caption']:.3f}, per token {scores['nll_per_token']:.4f}"
            result["eval"][split + suffix] = scores
            atomic_json(gens, os.path.join(run_dir, f"gens_{split}{suffix}.json"))
            log(f"{split}{suffix}: {summary}")
    torch.save(cond.state_dict(), os.path.join(run_dir, "cond.pt"))
    if len(lm.lora):
        torch.save(lm.lora.state_dict(), os.path.join(run_dir, "lora.pt"))
    atomic_json(result, result_path)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    log_file.close()
    return result


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--lm", required=True)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="caption", choices=list(MAX_NEW_TOKENS),
                    help="what the model is trained to write: a caption, the answer to a question, or the label of an image of a study.domain directory")
    ap.add_argument("--steps", type=int, default=None, help="train this many steps whatever the size of the training set (overrides --epochs)")
    ap.add_argument("--vqa", default=None, help="directory with the VQAv2 question and annotation files (see study/vqa.py)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=2.0, help="passes over the training images (one caption, or one question, per image per pass)")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--m", type=int, default=8, help="soft tokens produced by the prefix and the vector projection")
    ap.add_argument("--hidden", type=int, default=1024, help="width of the projection's two hidden layers; 0 for a single linear map")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--accum", type=int, default=1, help="compute each batch in this many pieces (same gradient, less GPU memory)")
    ap.add_argument("--lora", type=int, default=0, help="rank of low-rank adapters on the language model's attention (0: frozen model)")
    ap.add_argument("--lora_lr", type=float, default=1e-4)
    ap.add_argument("--images", default=None, help="directory with train2014/ and val2014/ (arms that read the pixels)")
    ap.add_argument("--enc_lr", type=float, default=1e-4, help="learning rate of a trained image encoder")
    ap.add_argument("--limit_train", type=int, default=None)
    ap.add_argument("--eval", nargs="*", default=["val:1000", "test"], help="splits to evaluate, optionally name:images")
    ap.add_argument("--eval_bs", type=int, default=128)
    ap.add_argument("--eval_shuffled", action="store_true", help="also evaluate with the expert's state taken from another image")
    ap.add_argument("--max_new_tokens", type=int, default=None, help="longest greedy reply (default: 30 tokens for a caption, 8 for an answer)")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--ckpt_every", type=int, default=500)
    ap.add_argument("--bench", type=int, default=0, help="run this many training steps, report speed and memory, write nothing")
    ap.add_argument("--force", action="store_true", help="ignore an existing result or checkpoint")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=list(DTYPES), help="precision of the language model (auto: bfloat16 on CUDA, float32 elsewhere)")
    return ap


if __name__ == "__main__":
    run(parser().parse_args())
