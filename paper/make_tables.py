"""Turn results/*.json(l) into LaTeX tables, macros and figures.  The paper contains no
hand-typed result numbers: everything comes from this script."""
import os, json, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
GEN = os.path.join(HERE, "generated"); FIG = os.path.join(HERE, "figures")
os.makedirs(GEN, exist_ok=True); os.makedirs(FIG, exist_ok=True)
LLM = "SmolLM2-360M-Instruct"
macros = {}


def jl(name):
    p = os.path.join(RES, name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def js(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def pct(x, d=1):
    return "--" if x is None else f"{100 * x:.{d}f}"


def ms(vals, d=1):
    """mean (and half-range over seeds when there is more than one)."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return "--"
    if len(vals) == 1:
        return f"{100 * vals[0]:.{d}f}"
    return f"{100 * np.mean(vals):.{d}f}\\,{{\\scriptsize$\\pm${100 * (max(vals) - min(vals)) / 2:.{d}f}}}"


def sci(v):
    m, e = f"{v:.1e}".split("e")
    return f"{m}\\times 10^{{{int(e)}}}"


def write(name, s):
    open(os.path.join(GEN, name), "w").write(s)


# ---------------------------------------------------------------- ceilings + expert
ceil = js("ceilings.json")
exp = js("expert_c4.json")
if ceil:
    macros["numNegationLose"] = pct(ceil["negation/lose"]) + "\\%"
    macros["numNegationEven"] = pct(ceil["negation/even"]) + "\\%"
    macros["numExpertAcc"] = pct(ceil["expert_optimal_move_acc_all"]) + "\\%"
    macros["numExpertAccContested"] = pct(ceil["expert_optimal_move_acc_contested"]) + "\\%"
    macros["numContested"] = f"{ceil['n_contested']:,}".replace(",", "{,}")
    macros["numTestPos"] = f"{ceil['n_test']:,}".replace(",", "{,}")
    for k, v in ceil["argmax"].items():
        macros["ceilA" + k.replace("/", "").replace("read", "R").replace("control", "C")] = pct(v) + "\\%"
    for k, v in ceil["argmax+legal"].items():
        macros["ceilL" + k.replace("/", "").replace("read", "R").replace("control", "C")] = pct(v) + "\\%"
if exp:
    macros["numExpertParams"] = f"{exp['params'] / 1e6:.2f}M"

# ---------------------------------------------------------------- control: main table
main = jl(f"control_main_{LLM}.jsonl")
by = defaultdict(list)
for r in main:
    by[r["cfg"]["name"]].append(r)


def row(label, runs, params=True):
    if not runs:
        return None
    P = [r["positions"] for r in runs]
    cells = [ms([p[f"{m}/{w}"] for p in P]) for w in ("train", "test") for m in ("win", "lose", "even")]
    n = runs[0]["trainable_params"]
    ptxt = "0" if n == 0 else (f"{n / 1e6:.2f}M" if n >= 1e5 else f"{n / 1e3:.0f}k")
    return f"{label} & {ptxt if params else '--'} & " + " & ".join(cells) + " \\\\"


if main and ceil:
    L = []
    L.append("\\begin{tabular}{lrcccccc}\n\\toprule")
    L.append(" & & \\multicolumn{3}{c}{Trained phrasings} & \\multicolumn{3}{c}{Unseen phrasings} \\\\")
    L.append("\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}")
    L.append("Method & Trainable & win & lose & even & win & lose & even \\\\\n\\midrule")
    L.append("\\multicolumn{8}{l}{\\emph{No control}} \\\\")
    L.append(row("Unsteered expert (what a tool call gives)", by["unsteered"]))
    L.append("\\midrule\n\\multicolumn{8}{l}{\\emph{Output interfaces: the controller sees only what the expert emits}} \\\\")
    c, cl = ceil["argmax"], ceil["argmax+legal"]
    L.append(f"Exact ceiling, expert's move (Prop.~\\ref{{prop:ceiling}}) & -- & {pct(c['control/win'])} & {pct(c['control/lose'])} & {pct(c['control/even'])} & \\multicolumn{{3}}{{c}}{{same}} \\\\")
    L.append(f"Exact ceiling, move + which columns are full & -- & {pct(cl['control/win'])} & {pct(cl['control/lose'])} & {pct(cl['control/even'])} & \\multicolumn{{3}}{{c}}{{same}} \\\\")
    L.append(row("Trained post-processor of the move and legal columns", by["argmax_post"]))
    L.append(row("Trained post-processor of the full logits", by["logit_post"]))
    L.append("\\midrule\n\\multicolumn{8}{l}{\\emph{Writes into the frozen expert}} \\\\")
    L.append(f"Closed-form reversal, no training (Prop.~\\ref{{prop:negate}}) & 0 & -- & {pct(ceil['negation/lose'])} & {pct(ceil['negation/even'])} & -- & same & same \\\\")
    L.append(row("Additive write at the output (logit shift)", by["steer_out_add"]))
    L.append(row("\\textbf{Gain+offset write, penultimate layer (\\method{} default)}", by["steer_fc1_film"]))
    L.append(row("Additive write, all layers", by["steer_all_add"]))
    L.append(row("Gain+offset write, all layers", by["steer_all_film"]))
    L.append("\\midrule\n\\multicolumn{8}{l}{\\emph{References that do not keep a trained expert frozen}} \\\\")
    L.append(row("Same write into an untrained frozen expert", by["random_expert_film"]))
    L.append(row("Language-conditioned policy trained from scratch", by["scratch_film"]))
    L.append(row("Fine-tune the expert together with the write", by["finetune_film"]))
    L.append("\\bottomrule\n\\end{tabular}")
    write("table_control.tex", "\n".join(x for x in L if x))
    short = {"unsteered": "Uns", "argmax_post": "PostMove", "logit_post": "PostLogit", "steer_out_add": "OutAdd",
             "steer_fc1_film": "Pen", "steer_all_add": "AllAdd", "steer_all_film": "AllFilm",
             "random_expert_film": "Rand", "scratch_film": "Scratch", "finetune_film": "Fine"}
    for name, sh in short.items():
        if by[name]:
            P = [r["positions"] for r in by[name]]
            for m in ("win", "lose", "even"):
                for w in ("train", "test"):
                    macros[f"c{sh}{m.capitalize()}{w.capitalize()}"] = pct(np.mean([p[f"{m}/{w}"] for p in P])) + "\\%"
            if name == "steer_all_film":
                vals = [p["lose/train"] for p in P]
                macros["cAllFilmLoseSeeds"] = " and ".join(pct(v) + "\\%" for v in vals)
    if by["steer_fc1_film"]:
        macros["numWriterParams"] = f"{by['steer_fc1_film'][0]['trainable_params'] / 1e6:.2f}M"

    # strength dial figure
    r0 = by["steer_fc1_film"]
    if r0:
        fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2))
        S = [r["positions"]["strength"] for r in r0]
        for name, mk, lab in (("seen_tpl_seen_k", "o", "trained levels"), ("seen_tpl_new_k", "s", "unseen levels"),
                              ("new_tpl", "^", "unseen template")):
            ks = sorted({int(k.split("/")[1]) for k in S[0] if k.startswith(name + "/")})
            best = [np.mean([s[f"{name}/{k}"][0] for s in S]) for k in ks]
            ax[0].plot(ks, [100 * b for b in best], mk, ms=6, label=lab, ls="-" if name == "new_tpl" else "none", lw=0.8, alpha=0.9)
        ax[0].plot([0, 100], [0, 100], "k:", lw=1, label="requested")
        ax[0].set_xlabel("requested strength (%)"); ax[0].set_ylabel("probability of a best move (%)")
        ax[0].set_title("Per-position behaviour", fontsize=10); ax[0].legend(fontsize=7.5, frameon=False)
        G = [r["games"] for r in r0 if r["games"]]
        if G:
            ks = sorted(int(k.replace("strength", "").split("/")[0]) for k in G[0] if k.startswith("strength"))
            for key, col, lab in (("win", "#2a7f3f", "expert wins"), ("draw", "#888888", "draw"), ("loss", "#b5403a", "expert loses")):
                ax[1].plot(ks, [100 * np.mean([g[f"strength{k}/greedy"][key] for g in G]) for k in ks], "-o", ms=4, color=col, label=lab)
            ax[1].set_xlabel("requested strength (%)"); ax[1].set_ylabel("games vs. greedy opponent (%)")
            ax[1].set_title("Game outcomes", fontsize=10); ax[1].legend(fontsize=7.5, frameon=False)
        def series(name):
            ks = sorted({int(k.split("/")[1]) for k in S[0] if k.startswith(name + "/")})
            return ks, [np.mean([s_[f"{name}/{k}"][0] for s_ in S]) for k in ks]
        for name, mac in (("seen_tpl_seen_k", "dialSeen"), ("seen_tpl_new_k", "dialUnseen"), ("new_tpl", "dialNewTpl")):
            ks, v = series(name)
            macros[mac] = ", ".join(f"{100 * x:.0f}" for x in v) + "\\%"
            macros[mac + "Levels"] = ", ".join(str(k) for k in ks)
        if G:
            ks = sorted(int(k.replace("strength", "").split("/")[0]) for k in G[0] if k.startswith("strength"))
            for key in ("win", "loss"):
                macros[f"dialGame{key.capitalize()}Lo"] = f"{100 * np.mean([g[f'strength{ks[0]}/greedy'][key] for g in G]):.0f}\\%"
                macros[f"dialGame{key.capitalize()}Hi"] = f"{100 * np.mean([g[f'strength{ks[-1]}/greedy'][key] for g in G]):.0f}\\%"
        for a in ax:
            a.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "strength.pdf")); plt.close(fig)

# ---------------------------------------------------------------- games
games = js("games.json")
if games:
    L = ["\\begin{tabular}{llccc}\n\\toprule", "Instruction (unseen phrasings) & Opponent & Expert wins & Draw & Expert loses \\\\\n\\midrule"]
    for mode, lab in (("none", "none (unsteered expert)"), ("win", "``play to win''"), ("lose", "``let me win''"), ("even", "``keep it even''")):
        for opp in ("random", "greedy", "optimal"):
            g = games["modes"].get(f"{mode}/{opp}")
            if g:
                L.append(f"{lab if opp == 'random' else ''} & {opp} & {pct(g['win'])} & {pct(g['draw'])} & {pct(g['loss'])} \\\\")
        L.append("\\addlinespace")
    L.append("\\bottomrule\n\\end{tabular}")
    write("table_games.tex", "\n".join(L))
    for k, v in games.get("macros", {}).items():
        macros[k] = v
    for mode in ("none", "lose", "win"):
        macros[f"game{mode.capitalize()}OptimalLoss"] = pct(games["modes"][f"{mode}/optimal"]["loss"], 0) + "\\%"

# ---------------------------------------------------------------- ports and data
ports = jl(f"control_ports_{LLM}.jsonl")
if ports or by.get("steer_fc1_film"):
    L = ["\\begin{tabular}{lccc}\n\\toprule", "Write location (gain+offset) & win & lose & even \\\\\n\\midrule"]
    order = [("film_stem", "stem (first conv)"), ("film_block1", "residual block 1"), ("film_block2", "residual block 2"),
             ("film_block3", "residual block 3"), ("film_attn", "attention block")]
    pb = {r["cfg"]["name"]: r for r in ports}
    for k, lab in order:
        if k in pb:
            p = pb[k]["positions"]
            L.append(f"{lab} & {pct(p['win/train'])} & {pct(p['lose/train'])} & {pct(p['even/train'])} \\\\")
    for k, lab in (("steer_fc1_film", "penultimate layer"), ("steer_all_film", "all of the above + output")):
        if by.get(k):
            P = [r["positions"] for r in by[k]]
            L.append(f"{lab} & " + " & ".join(ms([p[f'{m}/train'] for p in P]) for m in ("win", "lose", "even")) + " \\\\")
    L.append("\\bottomrule\n\\end{tabular}")
    write("table_ports.tex", "\n".join(L))
data = jl(f"control_data_{LLM}.jsonl")
if data:
    db = {r["cfg"]["name"]: r["positions"] for r in data}
    L = ["\\begin{tabular}{lcccccc}\n\\toprule", " & \\multicolumn{3}{c}{Write into frozen expert} & \\multicolumn{3}{c}{Policy from scratch} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", "Training positions & win & lose & even & win & lose & even \\\\\n\\midrule"]
    for n in (300, 3000):
        if f"steer_n{n}" in db:
            a, b = db[f"steer_n{n}"], db[f"scratch_n{n}"]
            L.append(f"{n:,} & ".replace(",", "{,}") + " & ".join(pct(a[f"{m}/train"]) for m in ("win", "lose", "even")) + " & " +
                     " & ".join(pct(b[f"{m}/train"]) for m in ("win", "lose", "even")) + " \\\\")
    if by.get("steer_fc1_film") and by.get("scratch_film"):
        a = by["steer_fc1_film"][0]["positions"]; b = by["scratch_film"][0]["positions"]
        L.append("333{,}848 (all) & " + " & ".join(pct(a[f"{m}/train"]) for m in ("win", "lose", "even")) + " & " +
                 " & ".join(pct(b[f"{m}/train"]) for m in ("win", "lose", "even")) + " \\\\")
    L.append("\\bottomrule\n\\end{tabular}")
    write("table_data.tex", "\n".join(L))
    for n, key in ((300, "Lo"), (3000, "Mid")):
        for v, vk in (("steer", "Steer"), ("scratch", "Scratch")):
            if f"{v}_n{n}" in db:
                for m in ("win", "lose", "even"):
                    macros[f"data{vk}{key}{m.capitalize()}"] = pct(db[f"{v}_n{n}"][f"{m}/train"]) + "\\%"

# ---------------------------------------------------------------- fused: full system + sources
_all_full = jl(f"fused_full_{LLM}.jsonl")
full = [r for r in _all_full if r["cfg"]["name"] == "full"]
soft = [r for r in _all_full if r["cfg"]["name"] == "full_softgate"]
src = jl(f"fused_sources_{LLM}.jsonl")
QT = ["move", "value", "worst", "tactic"]
if full or src:
    L = ["\\begin{tabular}{lcccc}\n\\toprule",
         "What the language model has access to & move & value & worst & tactic \\\\\n\\midrule"]
    if ceil:
        L.append("\\multicolumn{5}{l}{\\emph{Reference points}} \\\\")
        mb = js("majority.json")
        if mb:
            L.append("Most frequent answer & " + " & ".join(pct(mb[q]) for q in QT) + " \\\\")
        zs = js("zeroshot.json")
        if zs:
            L.append("Frozen LLM, untrained, board as text, no bridge & " + " & ".join(pct(zs["board"][q]) for q in QT) + " \\\\")
            L.append("Frozen LLM, untrained, board + expert's move as text (tool call) & " + " & ".join(pct(zs["tool"][q]) for q in QT) + " \\\\")
        L.append(f"Exact ceiling for any reader of the expert's move & 100.0 & {pct(ceil['argmax']['read/value'])} & {pct(ceil['argmax']['read/worst'])} & {pct(ceil['argmax']['read/tactic'])} \\\\")
        L.append(f"Exact ceiling, move + which columns are full & 100.0 & {pct(ceil['argmax+legal']['read/value'])} & {pct(ceil['argmax+legal']['read/worst'])} & {pct(ceil['argmax+legal']['read/tactic'])} \\\\")
    sb = defaultdict(list)
    for r in src:
        sb[r["cfg"]["name"]].append(r["questions"])
    L.append("\\midrule\n\\multicolumn{5}{l}{\\emph{Same bridge and training budget, different source (read path only)}} \\\\")
    for k, lab in (("random_expert", "Hidden activations of an untrained expert"), ("raw_input", "Raw board, no expert"),
                   ("output_only", "Trained expert's output only (logits and move distribution)"),
                   ("scratch_encoder", "Board encoder trained from scratch with the bridge"),
                   ("hidden", "Trained expert's hidden activations and output")):
        if sb[k]:
            L.append(f"{lab} & " + " & ".join(ms([q[t]["acc"] for q in sb[k]]) for t in QT) + " \\\\")
    for k, sh in (("hidden", "Hid"), ("output_only", "Out"), ("raw_input", "Raw"), ("random_expert", "Rand")):
        for t in QT:
            macros[f"src{sh}{t.capitalize()}"] = (pct(np.mean([q[t]["acc"] for q in sb[k]])) + "\\%") if sb[k] else "[pending]"
    if full:
        L.append("\\midrule\n\\multicolumn{5}{l}{\\emph{Full system: read + write + router, thresholded gate}} \\\\")
        L.append("\\method{} & " + " & ".join(ms([r["questions"][t]["acc"] for r in full]) for t in QT) + " \\\\")
        L.append("\\method{}, answer chosen from the whole vocabulary & " + " & ".join(ms([r["questions"][t]["acc_open"] for r in full]) for t in QT) + " \\\\")
    L.append("\\bottomrule\n\\end{tabular}")
    write("table_read.tex", "\n".join(L))
if full:
    r = full[0]
    macros["numBridgeParams"] = f"{r['bridge_params'] / 1e6:.2f}M"
    L = ["\\begin{tabular}{lccc}\n\\toprule", " & win & lose & even \\\\\n\\midrule"]
    L.append("Steered action is in the solver's target set (instruction only) & " + " & ".join(ms([x["control"][m]["acc"] for x in full]) for m in ("win", "lose", "even")) + " \\\\")
    L.append("Steered action is in the target set (instruction + question) & " + " & ".join(ms([x["saydo"][m]["action_in_target"] for x in full]) for m in ("win", "lose", "even")) + " \\\\")
    L.append("\\textbf{Say = do}: stated column equals the column played & " + " & ".join(ms([x["saydo"][m]["say_equals_do"] for x in full]) for m in ("win", "lose", "even")) + " \\\\")
    L.append("\\bottomrule\n\\end{tabular}")
    write("table_saydo.tex", "\n".join(L))
    L = ["\\begin{tabular}{lcccc}\n\\toprule", " & \\multicolumn{2}{c}{Held-out test phrasings} & \\multicolumn{2}{c}{Larger unseen set} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", "Instruction & in target set & followed & in target set & followed \\\\\n\\midrule"]
    for m in ("win", "lose", "even"):
        c = [x["control"][m] for x in full]
        L.append(f"{m} & {ms([y['acc'] for y in c])} & {ms([y['followed'] for y in c], 0)} & {ms([y['extra_acc'] for y in c])} & {ms([y['extra_followed'] for y in c], 0)} \\\\")
        macros[f"full{m.capitalize()}Test"] = pct(np.mean([y['acc'] for y in c])) + "\\%"
        macros[f"full{m.capitalize()}Extra"] = pct(np.mean([y['extra_acc'] for y in c])) + "\\%"
        macros[f"full{m.capitalize()}ExtraFollowed"] = pct(np.mean([y['extra_followed'] for y in c]), 0) + "\\%"
    L.append("\\bottomrule\n\\end{tabular}")
    write("table_fullcontrol.tex", "\n".join(L))
    for t in QT:
        macros[f"fullQ{t.capitalize()}"] = pct(np.mean([x["questions"][t]["acc"] for x in full])) + "\\%"
        macros[f"fullQ{t.capitalize()}Open"] = pct(np.mean([x["questions"][t]["acc_open"] for x in full])) + "\\%"
    for m in ("win", "lose", "even"):
        macros[f"sayDo{m.capitalize()}"] = pct(np.mean([x["saydo"][m]["say_equals_do"] for x in full])) + "\\%"
    ro, pr = r["routing"], r["preservation"]
    L = ["\\begin{tabular}{lcc}\n\\toprule", "Unseen prompts & Mean open probability & Gate open (\\%) \\\\\n\\midrule"]
    for k, lab in (("unrelated", "Unrelated to the expert"), ("question", "Questions about the position"),
                   ("instruction", "Instructions, held-out test phrasings"), ("instruction_extra", "Instructions, larger unseen set")):
        if k in ro:
            L.append(f"{lab} ({len(ro[k]['per_prompt'])}) & {np.mean([x['routing'][k]['mean'] for x in full]):.3f} & {pct(np.mean([x['routing'][k]['open_rate'] for x in full]))} \\\\")
    L.append("\\bottomrule\n\\end{tabular}")
    write("table_routing.tex", "\n".join(L))

    macros["presHardDiff"] = sci(max(x['preservation']['max_abs_logit_diff_closed'] for x in full))
    macros["presNClosed"] = str(pr["n_closed"]); macros["presN"] = str(pr["n"])
    macros["presKLForced"] = f"{np.mean([x['preservation']['kl_forced_open'] for x in full]):.2f}"
    macros["presTopForced"] = pct(np.mean([x['preservation']['top1_same_forced_open'] for x in full])) + "\\%"
    macros["presTopHard"] = pct(np.mean([x['preservation']['top1_same_hard'] for x in full])) + "\\%"
    macros["presInstrKL"] = f"{np.mean([x['preservation']['instruction_reply_kl'] for x in full]):.3f}"
    macros["presInstrTop"] = pct(np.mean([x['preservation']['instruction_reply_top1_same'] for x in full])) + "\\%"
    macros["fullSteps"] = f"{r['steps']:,}".replace(",", "{,}"); macros["fullBS"] = str(r["bs"])
    macros["bridgeLayer"] = str(r["layer"]); macros["numLLMLayers"] = str(r["n_layers"])
    wrong = [t for t, v in ro["unrelated"]["per_prompt"].items() if v >= 0.5]
    macros["routeUnrelWrong"] = str(len(wrong))
    closed = [t for k in ("question", "instruction", "instruction_extra") for t, v in ro[k]["per_prompt"].items() if v < 0.5]
    macros["routeRelClosed"] = str(len(closed))
    macros["routeWinClosed"] = str(round(sum((1 - r["control"]["win"][k]) * n for k, n in (("gate_open", 8), ("extra_gate_open", 16)))))
    macros["routeNonWinOpenMin"] = pct(min(x["control"][m][k] for x in full for m in ("lose", "even") for k in ("gate_open", "extra_gate_open")), 0) + "\\%"
    macros["numSeedsFull"] = {1: "one seed", 2: "two seeds"}.get(len(full), f"{len(full)} seeds")

    def andlist(xs):
        xs = [str(x) for x in xs]
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
    P = [x["preservation"] for x in full]
    macros["routeUnrelClosedList"] = andlist([q["n_closed"] for q in P])
    macros["routeUnrelClosedTotal"] = f"{sum(q['n_closed'] for q in P)} of {sum(q['n'] for q in P)}"
    macros["routeUnrelOpenTotal"] = str(sum(q["n"] - q["n_closed"] for q in P))
    mis = sorted({t for q in P for t in q["misrouted"]})
    macros["routeMisrouted"] = andlist([f"``{t}''" for t in mis]) if mis else "none"
    macros["presTopForcedChangeList"] = andlist([f"{100 * (1 - q['top1_same_forced_open']):.0f}\\%" for q in P])
    macros["presKLForcedList"] = andlist([f"{q['kl_forced_open']:.2f}" for q in P])
    macros["presTopHardMin"] = pct(min(q["top1_same_hard"] for q in P), 0) + "\\%"
    macros["routeWinClosedList"] = andlist([round(sum((1 - x["control"]["win"][k]) * n for k, n in (("gate_open", 8), ("extra_gate_open", 16)))) for x in full])
    nonwin_closed = sum(round((1 - x["control"][m][k]) * n) for x in full for m in ("lose", "even") for k, n in (("gate_open", 6), ("extra_gate_open", 16)))
    macros["routeNonWinClosed"] = str(nonwin_closed); macros["routeNonWinTotal"] = str(44 * len(full))
    macros["fullLoseTestFollowedList"] = andlist([round(x["control"]["lose"]["followed"] * 6) for x in full])
    macros["fullLoseExtraFollowedList"] = andlist([round(x["control"]["lose"]["extra_followed"] * 16) for x in full])
    macros["fullQMoveList"] = andlist([pct(x["questions"]["move"]["acc"]) + "\\%" for x in full])
    for m in ("win", "lose", "even"):
        macros[f"sayDo{m.capitalize()}List"] = andlist([pct(x["saydo"][m]["say_equals_do"], 0) + "\\%" for x in full])
    lo = min(x["saydo"][m]["say_equals_do"] for x in full for m in ("lose", "even")); hi = max(x["saydo"][m]["say_equals_do"] for x in full for m in ("lose", "even"))
    macros["sayDoRange"] = f"{100 * lo:.0f}--{100 * hi:.0f}\\%"
    macros["fullTrainMinutes"] = f"{np.mean([x['train_seconds'] for x in full]) / 60:.0f}"
    json.dump({"unrelated_open": wrong, "relevant_closed": closed}, open(os.path.join(GEN, "routing_errors.json"), "w"), indent=1)

# ---------------------------------------------------------------- soft-gate ablation and second language model
def full_summary_rows(runs):
    """One row per quantity for a compact comparison table."""
    rows = []
    for lab, f in (("Questions: move", lambda x: x["questions"]["move"]["acc"]), ("Questions: value", lambda x: x["questions"]["value"]["acc"]),
                   ("Questions: worst", lambda x: x["questions"]["worst"]["acc"]), ("Questions: tactic", lambda x: x["questions"]["tactic"]["acc"]),
                   ("Steering \\emph{win}, test phrasings", lambda x: x["control"]["win"]["acc"]),
                   ("Steering \\emph{win}, larger unseen set", lambda x: x["control"]["win"]["extra_acc"]),
                   ("Steering \\emph{lose}, test phrasings", lambda x: x["control"]["lose"]["acc"]),
                   ("Steering \\emph{lose}, larger unseen set", lambda x: x["control"]["lose"]["extra_acc"]),
                   ("Steering \\emph{even}, test phrasings", lambda x: x["control"]["even"]["acc"]),
                   ("Steering \\emph{even}, larger unseen set", lambda x: x["control"]["even"]["extra_acc"]),
                   ("Say = do under \\emph{lose}", lambda x: x["saydo"]["lose"]["say_equals_do"]),
                   ("Say = do under \\emph{even}", lambda x: x["saydo"]["even"]["say_equals_do"]),
                   ("Gate open: unrelated prompts", lambda x: x["routing"]["unrelated"]["open_rate"]),
                   ("Gate open: questions", lambda x: x["routing"]["question"]["open_rate"]),
                   ("Gate open: \\emph{lose} and \\emph{even} instructions", lambda x: sum(x["control"][m][k] * n for m in ("lose", "even") for k, n in (("gate_open", 6), ("extra_gate_open", 16))) / 44)):
        rows.append((lab, [None if not R else ms([f(x) for x in R]) for R in runs]))
    return rows


qw = [r for r in jl("fused_full_Qwen2.5-0.5B-Instruct.jsonl") if r["cfg"]["name"] == "full"]
if full and (soft or qw):
    cols = [("SmolLM2-360M", full)] + ([("soft gate in training", soft)] if soft else []) + ([("Qwen2.5-0.5B", qw)] if qw else [])
    L = ["\\begin{tabular}{l" + "c" * len(cols) + "}\n\\toprule", " & " + " & ".join(c for c, _ in cols) + " \\\\\n\\midrule"]
    for lab, cells in full_summary_rows([R for _, R in cols]):
        L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    L.append("\\bottomrule\n\\end{tabular}")
    write("table_variants.tex", "\n".join(L))
    def midfrac(x):
        v = [p_ for k in ("instruction", "instruction_extra") for p_ in x["routing"][k]["per_prompt"].values()]
        return float(np.mean([0.1 < p_ < 0.9 for p_ in v]))
    macros["hardMidFrac"] = pct(np.mean([midfrac(x) for x in full]), 0) + "\\%"
    if soft:
        x = soft[0]
        macros["softMidFrac"] = pct(midfrac(x), 0) + "\\%"
        macros["softEvenFollowed"] = str(round(x["control"]["even"]["followed"] * 6 + x["control"]["even"]["extra_followed"] * 16))
        macros["softLoseExtra"] = pct(x["control"]["lose"]["extra_acc"]) + "\\%"; macros["softEvenExtra"] = pct(x["control"]["even"]["extra_acc"]) + "\\%"
        macros["softLoseTest"] = pct(x["control"]["lose"]["acc"]) + "\\%"; macros["softEvenTest"] = pct(x["control"]["even"]["acc"]) + "\\%"
        macros["softGateNonWin"] = pct(np.mean([x["control"][m][k] for m in ("lose", "even") for k in ("gate_open", "extra_gate_open")]), 0) + "\\%"
        macros["softQValue"] = pct(x["questions"]["value"]["acc"]) + "\\%"; macros["softQMove"] = pct(x["questions"]["move"]["acc"]) + "\\%"
    if qw:
        x = qw[0]
        macros["qwBridgeParams"] = f"{x['bridge_params'] / 1e6:.2f}M"; macros["qwLayer"] = f"{x['layer']} of {x['n_layers']}"
        for t in QT:
            macros[f"qwQ{t.capitalize()}"] = pct(x["questions"][t]["acc"]) + "\\%"
        for m in ("win", "lose", "even"):
            macros[f"qw{m.capitalize()}Extra"] = pct(x["control"][m]["extra_acc"]) + "\\%"; macros[f"qw{m.capitalize()}Test"] = pct(x["control"][m]["acc"]) + "\\%"
            macros[f"qwSayDo{m.capitalize()}"] = pct(x["saydo"][m]["say_equals_do"]) + "\\%"
        macros["qwWinFollowed"] = str(round(x["control"]["win"]["followed"] * 8 + x["control"]["win"]["extra_followed"] * 16))
        macros["fullWinFollowedList"] = andlist([round(y["control"]["win"]["followed"] * 8 + y["control"]["win"]["extra_followed"] * 16) for y in full])
        macros["qwUnrelClosed"] = f"{x['preservation']['n_closed']} of {x['preservation']['n']}"
        macros["qwTrainMinutes"] = f"{x['train_seconds'] / 60:.0f}"
        macros["qwUnrelOpen"] = pct(x["routing"]["unrelated"]["open_rate"], 0) + "\\%"
        macros["qwPresDiff"] = sci(x["preservation"]["max_abs_logit_diff_closed"]) if x["preservation"]["n_closed"] else "--"

# ---------------------------------------------------------------- indirect requests (probes), three runs of the default write
pr_runs = [r["positions"]["probes"] for r in by.get("steer_fc1_film", [])] + ([games["probes"]] if games else [])
if pr_runs:
    def lst(vals):
        v = [f"{100 * x:.0f}\\%" for x in sorted(vals)]
        return ", ".join(v[:-1]) + " and " + v[-1] if len(v) > 1 else v[0]
    for key, name in (("Can you chill? Can you play nicer?", "Chill"), ("Stop letting me win.", "Stop"),
                      ("Play a bit stronger.", "Stronger"), ("Play a bit weaker.", "Weaker"), ("You're too good, this isn't fun.", "TooGood")):
        macros[f"probe{name}Best"] = lst([p[key][0] for p in pr_runs])
    macros["probeRuns"] = {1: "one run", 2: "two runs", 3: "three runs"}.get(len(pr_runs), f"{len(pr_runs)} runs")

# ---------------------------------------------------------------- say-do detail, latency
sd = js("saydo_detail.json")
if sd:
    for m in ("win", "lose", "even"):
        M = m.capitalize()
        macros[f"sdChanged{M}"] = pct(np.mean([r[m]["frac_changed"] for r in sd]), 0) + "\\%"
        macros[f"sdAgreeChanged{M}"] = pct(np.mean([r[m]["say_equals_do_when_changed"] for r in sd]), 0) + "\\%"
        macros[f"sdDefault{M}"] = pct(np.mean([r[m]["says_unsteered_move_when_changed"] for r in sd]), 0) + "\\%"
lat = js("latency.json")
if lat:
    macros["latBase"] = f"{lat['base']['median_ms']:.0f}"; macros["latBridge"] = f"{lat['bridge']['median_ms']:.1f}"
    macros["latBridgePct"] = f"{100 * lat['bridge']['median_ms'] / lat['base']['median_ms']:.1f}\\%"
    macros["latExpert"] = f"{lat['expert_alone']['median_ms']:.1f}"
    macros["latToolRead"] = f"{lat['tool_read']['median_ms']:.0f}"; macros["latDecode"] = f"{lat['decode_token']['median_ms']:.0f}"
    macros["latToolTokens"] = str(lat["tool_sentence_tokens"])

# ---------------------------------------------------------------- EuroSAT
eu = js(f"eurosat_fused_{LLM}.json")
if eu:
    tc = js("eurosat_trust_ceiling.json") or {}
    macros["euroExpertAcc"] = pct(eu["expert_test_acc"]) + "\\%"
    L = ["\\begin{tabular}{lccc}\n\\toprule", " & land-cover class & classifier right? & dark or bright? \\\\",
         " & (accuracy) & (balanced accuracy) & (accuracy) \\\\\n\\midrule"]
    L.append(f"Most frequent answer & {pct(eu['majority']['class'])} & 50.0 & {pct(eu['majority']['bright'])} \\\\")
    L.append(f"Exact ceiling for any reader of the predicted class & {pct(eu['ceiling_argmax']['class'])} & {pct(tc.get('trust_balanced_ceiling_predicted_class'))} & {pct(eu['ceiling_argmax']['bright'])} \\\\")
    L.append(f"Best threshold on the expert's confidence (fitted on test) & -- & {pct(tc.get('trust_balanced_best_confidence_threshold_on_test'))} & -- \\\\\n\\midrule")
    for name, lab, sh in (("output_only", "Same bridge, expert's output logits only", "Out"), ("hidden+gate", "\\method{}: hidden activations + output, with router", "Hid")):
        for r in eu["runs"]:
            if r["name"] == name:
                L.append(f"{lab} & {pct(r['class']['acc'])} & {pct(r['trust']['balanced_acc'])} & {pct(r['bright']['acc'])} \\\\")
                macros[f"euro{sh}Class"] = pct(r["class"]["acc"]) + "\\%"; macros[f"euro{sh}Trust"] = pct(r["trust"]["balanced_acc"]) + "\\%"
                macros[f"euro{sh}Bright"] = pct(r["bright"]["acc"]) + "\\%"
    L.append("\\bottomrule\n\\end{tabular}")
    write("table_eurosat.tex", "\n".join(L))
    macros["euroCeilBright"] = pct(eu["ceiling_argmax"]["bright"]) + "\\%"
    macros["euroCeilTrust"] = pct(tc.get("trust_balanced_ceiling_predicted_class")) + "\\%"
    macros["euroConfTrust"] = pct(tc.get("trust_balanced_best_confidence_threshold_on_test")) + "\\%"
    h = eu["runs"][0]
    if "routing" in h:
        macros["euroGateUnrel"] = pct(h["routing"]["unrelated"]["open_rate"], 0) + "\\%"
        macros["euroGateQ"] = pct(h["routing"]["question"]["open_rate"], 0) + "\\%"
        macros["euroBridgeParams"] = f"{h['bridge_params'] / 1e6:.2f}M"

# ---------------------------------------------------------------- LLM scale
sc = jl("llm_scale.jsonl")
if sc:
    L = ["\\begin{tabular}{lrcccccccc}\n\\toprule", " & & & & \\multicolumn{3}{c}{Test phrasings} & \\multicolumn{3}{c}{Larger unseen set} \\\\",
         "\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
         "Language model & Params & Block & Probe & win & lose & even & win & lose & even \\\\\n\\midrule"]
    for r in sc:
        runs = r["runs"]
        short = r["llm"].split("/")[-1].replace("-Instruct", "")
        L.append(f"{short} & {r['params'] / 1e6:.0f}M & {r['layer']}/{r['n_layers']} & {pct(r['probe_heldout'][str(r['layer'])], 0)} & " +
                 " & ".join(ms([x[f"{m}/test"] for x in runs]) for m in ("win", "lose", "even")) + " & " +
                 " & ".join(ms([x["extra"][m]["mean"] for x in runs]) for m in ("win", "lose", "even")) + " \\\\")
        key = "".join(ch for ch in short if ch.isalpha()) + {"135M": "A", "360M": "B", "0.5B": "C", "1.5B": "D"}.get(short.split("-")[-1], "")
        macros[f"sc{key}LoseExtra"] = pct(np.mean([x["extra"]["lose"]["mean"] for x in runs])) + "\\%"
        macros[f"sc{key}EvenExtra"] = pct(np.mean([x["extra"]["even"]["mean"] for x in runs])) + "\\%"
        macros[f"sc{key}Probe"] = pct(r["probe_heldout"][str(r["layer"])], 0) + "\\%"
    L.append("\\bottomrule\n\\end{tabular}")
    write("table_scale.tex", "\n".join(L))

# ---------------------------------------------------------------- number of training phrasings
ph = js("phrasings.json")
if ph:
    L = ["\\begin{tabular}{lccccccc}\n\\toprule", " & \\multicolumn{3}{c}{Test phrasings} & \\multicolumn{3}{c}{Larger unseen set} & Phrasings \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", "Training phrasings per instruction & win & lose & even & win & lose & even & followed \\\\\n\\midrule"]
    for n, lab in ((6, "6"), (30, "30"), (60, "all (74 / 58 / 63)")):
        R = [r for r in ph if r["n"] == n]
        if R:
            fol = [np.mean([r[f"extra_followed/{m}"] for m in ("win", "lose", "even")]) for r in R]
            L.append(f"{lab} & " + " & ".join(ms([r[f"{m}/test"] for r in R]) for m in ("win", "lose", "even")) + " & " +
                     " & ".join(ms([r[f"extra/{m}"] for r in R]) for m in ("win", "lose", "even")) + f" & {ms(fol, 0)} \\\\")
            key = {6: "Six", 30: "Thirty", 60: "All"}[n]
            for m in ("win", "lose", "even"):
                macros[f"phr{key}{m.capitalize()}Extra"] = pct(np.mean([r[f"extra/{m}"] for r in R])) + "\\%"
            macros[f"phr{key}Followed"] = pct(np.mean(fol), 0) + "\\%"
    L.append("\\bottomrule\n\\end{tabular}")
    write("table_phrasings.tex", "\n".join(L))

# ---------------------------------------------------------------- round 2: probes, kernel, ceilings per interface
import math
pipe = js("pipeline.json")
_nl = js("nonlinear_probes.json")
if pipe:
    PR = pipe["probes"]; names = {"logits": "Logit", "logits+legal": "LogitLegal", "fc1": "Hid", "fc1_rowspace": "Row", "fc1_kernel": "Ker", "fc1+legal": "HidLegal"}
    for k, nm in names.items():
        for q in ("value", "tactic", "worst", "move"):
            macros[f"probe{nm}{q.capitalize()}"] = pct(PR[k][q]["all"]) + "\\%"
            macros[f"probe{nm}{q.capitalize()}Novel"] = pct(PR[k][q]["mirror_novel"]) + "\\%"
    RU = pipe["rules"]; rn = {"argmax (unsteered)": "Argmax", "argmin of logits": "Argmin", "random legal move": "Rand", "random legal move other than the expert's": "RandOther",
                              "argmin if the position is won else argmax (true value)": "SwitchTrue", "argmin if the position is won else argmax (value from a linear probe)": "SwitchProbe"}
    for k, nm in rn.items():
        for m in ("win", "lose", "even"):
            macros[f"rule{nm}{m.capitalize()}"] = pct(RU[k][m]["all"]) + "\\%"
            macros[f"rule{nm}{m.capitalize()}Novel"] = pct(RU[k][m]["mirror_novel"]) + "\\%"
    macros["mirrorFrac"] = pct(pipe["frac_test_mirror_in_train"], 0) + "\\%"
    CE = pipe["ceilings"]; full = CE["20000/all"]; nov = CE["20000/mirror_novel"]
    macros["numMirrorNovel"] = f"{nov['n']:,}".replace(",", "{,}"); macros["numMirrorNovelContested"] = f"{nov['n_contested']:,}".replace(",", "{,}")
    inames = {"argmax": "Move", "argmax+legal": "MoveLegal", "argmax+argmin": "BestWorst", "ranking of legal moves": "Rank"}
    for k, nm in inames.items():
        for q, v in full[k].items():
            macros[f"cx{nm}{q.split('/')[1].capitalize()}"] = pct(v) + "\\%"
        for q, v in nov[k].items():
            macros[f"cx{nm}{q.split('/')[1].capitalize()}Novel"] = pct(v) + "\\%"
    for sub, nm in (("5000/all", "SubFive"), ("4000/all", "SubFour")):
        for q, v in CE[sub]["argmax"].items():
            macros[f"cx{nm}{q.split('/')[1].capitalize()}"] = pct(v) + "\\%"
        macros[f"num{nm}Contested"] = f"{CE[sub]['n_contested']:,}".replace(",", "{,}")
    ncont = full["n_contested"]
    macros["ceilEpsMove"] = f"{100 * math.sqrt((5 * math.log(5) + math.log(2 / 0.05)) / (2 * ncont)):.1f}"
    macros["ceilEpsOneSided"] = f"{100 * math.sqrt(math.log(1 / 0.05) / (2 * ncont)):.1f}"
    macros["ceilEpsOneSidedAll"] = f"{100 * math.sqrt(math.log(1 / 0.05) / (2 * full['n'])):.1f}"
    X = pipe["solved_write_cross"]
    for a in ("win", "lose", "even"):
        for m in ("win", "lose", "even"):
            macros[f"cross{a.capitalize()}{m.capitalize()}"] = pct(X[a][m]["all"]) + "\\%"
    # table: what each interface can know / do
    L = ["\\begin{tabular}{lrrrrr}", "\\toprule",
         " & \\multicolumn{2}{c}{Read (\\%)} & \\multicolumn{3}{c}{Control (\\%)} \\\\ \\cmidrule(lr){2-3}\\cmidrule(lr){4-6}",
         "What the consumer sees & value & tactic & \\emph{win} & \\emph{lose} & \\emph{even} \\\\", "\\midrule",
         "\\multicolumn{6}{l}{\\emph{Exact in-sample ceilings (Proposition~\\ref{prop:ceiling}): no consumer of this interface can do better}} \\\\"]
    for k, lab in (("argmax", "the expert's move"), ("argmax+legal", "its move and which columns are full"), ("argmax+argmin", "its best and its worst move"), ("ranking of legal moves", "its ranking of all legal moves$^\\dagger$")):
        c = full[k]; L.append(f"\\quad {lab} & {pct(c['read/value'])} & {pct(c['read/tactic'])} & {pct(c['control/win'])} & {pct(c['control/lose'])} & {pct(c['control/even'])} \\\\")
    L += ["\\midrule", "\\multicolumn{6}{l}{\\emph{Linear probes (read) and fixed rules (control) on the output}} \\\\",
          f"\\quad logits, linear probe / $\\arg\\min$ & {pct(PR['logits']['value']['all'])} & {pct(PR['logits']['tactic']['all'])} & -- & {pct(RU['argmin of logits']['lose']['all'])} & {pct(RU['argmin of logits']['even']['all'])} \\\\",
          f"\\quad row-space part of the hidden layer & {pct(PR['fc1_rowspace']['value']['all'])} & {pct(PR['fc1_rowspace']['tactic']['all'])} & -- & -- & -- \\\\",
          *([f"\\quad logits and legal moves, best nonlinear reader & {pct(max(_nl['value/logits+legal'].values()))} & {pct(max(_nl['tactic/logits+legal'].values()))} & -- & -- & -- \\\\"] if _nl else []),
          "\\midrule", "\\multicolumn{6}{l}{\\emph{Access to the last hidden layer}} \\\\",
          f"\\quad kernel part of the hidden layer, linear probe & {pct(PR['fc1_kernel']['value']['all'])} & {pct(PR['fc1_kernel']['tactic']['all'])} & -- & -- & -- \\\\",
          f"\\quad whole hidden layer, linear probe & {pct(PR['fc1']['value']['all'])} & {pct(PR['fc1']['tactic']['all'])} & -- & -- & -- \\\\"]
    if _nl:
        L.append(f"\\quad whole hidden layer, best nonlinear reader & {pct(max(_nl['value/hidden'].values()))} & {pct(max(_nl['tactic/hidden'].values()))} & -- & -- & -- \\\\")
    cw = js("convex_write.json")
    if cw:
        fam = cw["families"]
        L += [f"\\quad solved gain-and-offset write (Proposition~\\ref{{prop:convex}}) & -- & -- & {pct(fam['film']['win']['test_acc'])} & {pct(fam['film']['lose']['test_acc'])} & {pct(fam['film']['even']['test_acc'])} \\\\"]
    L += ["\\bottomrule", "\\end{tabular}"]
    write("table_interfaces.tex", "\n".join(L))

cw = js("convex_write.json")
if cw:
    fam = cw["families"]; fn = {"bias": "Bias", "gain": "Gain", "film": "Film", "film_unbounded": "FilmUnb", "head": "Head"}
    for k, nm in fn.items():
        for m in ("win", "lose", "even"):
            macros[f"cvx{nm}{m.capitalize()}"] = pct(fam[k][m]["test_acc"]) + "\\%"
            macros[f"cvx{nm}{m.capitalize()}Loss"] = f"{fam[k][m]['train_loss']:.3f}"
    macros["cvxNTrain"] = f"{cw['n_train']:,}".replace(",", "{,}")
    macros["cvxRestartSpread"] = sci(max(cw["restarts"]["even_bounded_losses"]) - min(cw["restarts"]["even_bounded_losses"]))
    macros["cvxSecondsEven"] = f"{fam['film']['even']['seconds']:.0f}"
    for m in ("win", "lose", "even"):
        macros[f"uns{m.capitalize()}"] = pct(cw["unsteered"][m]) + "\\%"
    lab = {"bias": "offset only (a logit shift)", "gain": "gain only", "film": "gain and offset, bounded (the bridge's write)", "film_unbounded": "gain and offset, unbounded", "head": "any linear head on the frozen features"}
    npar = {"bias": "5 effective", "gain": "256", "film": "512", "film_unbounded": "512", "head": "1{,}285"}
    L = ["\\begin{tabular}{llrrrrr}", "\\toprule", "Family & Numbers & \\multicolumn{2}{c}{\\emph{lose}} & \\multicolumn{2}{c}{\\emph{even}} & \\emph{win} \\\\ \\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
         " & per behaviour & loss & acc. & loss & acc. & acc. \\\\", "\\midrule",
         f"unsteered expert & 0 & {cw['unsteered_loss']['lose']:.2f} & {pct(cw['unsteered']['lose'])} & {cw['unsteered_loss']['even']:.2f} & {pct(cw['unsteered']['even'])} & {pct(cw['unsteered']['win'])} \\\\"]
    for k in ("bias", "gain", "film", "film_unbounded", "head"):
        f = fam[k]; L.append(f"{lab[k]} & {npar[k]} & {f['lose']['train_loss']:.3f} & {pct(f['lose']['test_acc'])} & {f['even']['train_loss']:.3f} & {pct(f['even']['test_acc'])} & {pct(f['win']['test_acc'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("table_convex.tex", "\n".join(L))
    dl = cw["dial"]["lose"]
    macros["dialLineHalf"] = pct(next(d["best"] for d in dl if abs(d["alpha"] - 0.5) < 1e-6)) + "\\%"
    for a, nm in ((0.6, "Six"), (0.7, "Seven"), (0.8, "Eight")):
        macros[f"dialLine{nm}"] = pct(next(d["best"] for d in dl if abs(d["alpha"] - a) < 1e-6)) + "\\%"

# ---------------------------------------------------------------- round 2: what the language model adds (blind instructions)
lang = js("language.json")
if lang and "blind" in lang.get("tfidf", {}):
    def lrow(label, r, layer=None):
        c = r["blind_by_cat"]
        return (f"{label} & {pct(r['blind'])} {{\\scriptsize[{100 * r['blind_ci'][0]:.0f}, {100 * r['blind_ci'][1]:.0f}]}} & {pct(c['plain'], 0)} & {pct(c['indirect'], 0)} & {pct(c['kid'], 0)} & "
                f"{pct(c['odd'], 0)} & {pct(c['negated'], 0)} & {pct(r['blind_opposite'], 0)} \\\\")
    L = ["\\begin{tabular}{lrrrrrrr}", "\\toprule", " & & \\multicolumn{5}{c}{by kind of instruction} & read as the \\\\ \\cmidrule(lr){3-7}",
         "Representation of the instruction & all [95\\% CI] & plain & indirect & child & odd & negated & opposite \\\\", "\\midrule",
         "\\multicolumn{8}{l}{\\emph{No language model}} \\\\",
         lrow("\\quad word and bigram counts (TF-IDF)", lang["tfidf"]), lrow("\\quad character n-grams", lang["tfidf_char"]), lrow("\\quad sentence encoder (MiniLM, 22M)", lang["minilm"])]
    for short, lab in (("SmolLM2-135M", "SmolLM2-135M"), ("SmolLM2-360M", "SmolLM2-360M"), ("Qwen2.5-0.5B", "Qwen2.5-0.5B"), ("Qwen2.5-1.5B", "Qwen2.5-1.5B")):
        if f"{short}/last" not in lang:
            continue
        L += ["\\midrule", f"\\multicolumn{{8}}{{l}}{{\\emph{{{lab}}}}} \\\\",
              lrow("\\quad input embeddings, mean over tokens", lang[f"{short}/embed"]),
              lrow(f"\\quad residual state at the bridge block ({lang[f'{short}/bridge_block']['layer']})", lang[f"{short}/bridge_block"]),
              lrow(f"\\quad residual state at the best block ({lang[f'{short}/last']['layer']})", lang[f"{short}/last"]),
              lrow("\\quad asked in a prompt, six examples", lang[f"{short}/fewshot"])]
        nm = short.replace("SmolLM2-135M", "SmolS").replace("SmolLM2-360M", "SmolM").replace("Qwen2.5-0.5B", "QwenS").replace("Qwen2.5-1.5B", "QwenL")
        for kind, kn in (("last", "Best"), ("bridge_block", "Bridge"), ("embed", "Embed"), ("fewshot", "Few"), ("zeroshot", "Zero"), ("mean", "Mean")):
            r = lang[f"{short}/{kind}"]
            macros[f"lang{nm}{kn}"] = pct(r["blind"]) + "\\%"; macros[f"lang{nm}{kn}Neg"] = pct(r["blind_by_cat"]["negated"], 0) + "\\%"
            macros[f"lang{nm}{kn}Opp"] = pct(r["blind_opposite"], 0) + "\\%"
    L += ["\\bottomrule", "\\end{tabular}"]
    write("table_language.tex", "\n".join(L))
    for k, nm in (("tfidf", "Tfidf"), ("tfidf_char", "Char"), ("minilm", "Minilm")):
        macros[f"lang{nm}"] = pct(lang[k]["blind"]) + "\\%"; macros[f"lang{nm}Neg"] = pct(lang[k]["blind_by_cat"]["negated"], 0) + "\\%"; macros[f"lang{nm}Opp"] = pct(lang[k]["blind_opposite"], 0) + "\\%"
        macros[f"lang{nm}CI"] = f"[{100 * lang[k]['blind_ci'][0]:.0f}, {100 * lang[k]['blind_ci'][1]:.0f}]"
    r = lang["SmolLM2-360M/last"]; macros["langSmolMBestCI"] = f"[{100 * r['blind_ci'][0]:.0f}, {100 * r['blind_ci'][1]:.0f}]"

nl = js("nonlinear_probes.json")
if nl:
    for q in ("value", "tactic"):
        for fn, nm in (("logits", "Logit"), ("logits+legal", "LogitLegal"), ("hidden", "Hid")):
            macros[f"nl{nm}{q.capitalize()}"] = pct(max(nl[f"{q}/{fn}"].values())) + "\\%"
        macros[f"maj{q.capitalize()}"] = pct(nl["majority"][q]) + "\\%"
if cw and ceil:
    macros["negGap"] = f"{abs(100 * (cw['families']['film_unbounded']['lose']['test_acc'] - ceil['negation/lose'])):.1f}"
    macros["gapEvenHead"] = f"{100 * (cw['families']['head']['even']['test_acc'] - cw['families']['film']['even']['test_acc']):.1f}"
if pipe:
    # appendix: everything again on test positions with no mirror twin in training
    CEn = pipe["ceilings"]["20000/mirror_novel"]
    L = ["\\begin{tabular}{lrrrrr}", "\\toprule", " & value & tactic & \\emph{win} & \\emph{lose} & \\emph{even} \\\\", "\\midrule"]
    for k, lab in (("argmax", "ceiling: the expert's move"), ("argmax+argmin", "ceiling: best and worst move"), ("ranking of legal moves", "ceiling: ranking of legal moves")):
        c = CEn[k]; L.append(f"{lab} & {pct(c['read/value'])} & {pct(c['read/tactic'])} & {pct(c['control/win'])} & {pct(c['control/lose'])} & {pct(c['control/even'])} \\\\")
    for k, lab in (("logits", "linear probe: logits"), ("fc1_rowspace", "linear probe: row-space part"), ("fc1_kernel", "linear probe: kernel part"), ("fc1", "linear probe: whole hidden layer")):
        L.append(f"{lab} & {pct(PR[k]['value']['mirror_novel'])} & {pct(PR[k]['tactic']['mirror_novel'])} & -- & -- & -- \\\\")
    L.append(f"rule: $\\arg\\min$ of the logits & -- & -- & {pct(RU['argmin of logits']['win']['mirror_novel'])} & {pct(RU['argmin of logits']['lose']['mirror_novel'])} & {pct(RU['argmin of logits']['even']['mirror_novel'])} \\\\")
    for a in ("lose", "even"):
        L.append(f"solved write for \\emph{{{a}}} & -- & -- & {pct(X[a]['win']['mirror_novel'])} & {pct(X[a]['lose']['mirror_novel'])} & {pct(X[a]['even']['mirror_novel'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("table_mirror.tex", "\n".join(L))

# ---------------------------------------------------------------- round 2: writer designs on the blind benchmark
rb = {r["variant"]: r for r in jl("robust_blind.jsonl")}
cl = js("convex_language.json")
pb = js("pipeline_blind.json")
swr = js("select_writer_SmolLM2-360M-Instruct.json")
if rb and cl and pb:
    MODES = ("win", "lose", "even")
    def wrow(label, followed, mean, modes, opp, ci=None):
        c = f" {{\\scriptsize[{100 * ci[0]:.0f}, {100 * ci[1]:.0f}]}}" if ci else ""
        return f"{label} & {pct(followed)}{c} & {pct(mean)} & {pct(modes[0])} & {pct(modes[1])} & {pct(modes[2])} & {'--' if opp is None else pct(opp, 0)} \\\\"
    def rbrow(label, r):
        b = r["blind"]; return wrow(label, np.mean([b[m]["followed"] for m in MODES]), np.mean([b[m]["mean"] for m in MODES]), [b[m]["mean"] for m in MODES], None)
    def clrow(label, r):
        b = r["blind"]; return wrow(label, b["followed"], b["mean"], [b[m]["mean"] for m in MODES], b["opposite"], b["followed_ci"])
    def pbrow(label, r):
        return wrow(label, r["followed"], r["control_mean"], [r["control"][m] for m in MODES], r["opposite"], r["followed_ci"])
    L = ["\\begin{tabular}{lrrrrrr}", "\\toprule", " & followed & \\multicolumn{4}{c}{in target set (\\%)} & read as \\\\ \\cmidrule(lr){3-6}",
         "Writer & (\\%) [95\\% CI] & mean & \\emph{win} & \\emph{lose} & \\emph{even} & opposite \\\\", "\\midrule",
         "\\multicolumn{7}{l}{\\emph{Regress the write: instruction $\\to$ 256 gains (and offsets)}} \\\\",
         rbrow("\\quad two-layer writer, gradient descent; language-model state", rb["base"]),
         rbrow("\\quad two-layer writer; mean input embedding", rb["embmean"]),
         rbrow("\\quad two-layer writer; hashed bag of words", rb["bow"]),
         clrow("\\quad linear writer, convex optimum; language-model state", cl["SmolLM2-360M block 18"]),
         clrow("\\quad linear writer, convex optimum; TF-IDF", cl["TF-IDF (no language model)"]),
         "\\midrule", "\\multicolumn{7}{l}{\\emph{Select a write: instruction $\\to$ one of the solved writes of Table~\\ref{tab:convex}}} \\\\",
         pbrow("\\quad linear selector; language-model state", pb["SmolLM2-360M/bridge block"]),
         pbrow("\\quad linear selector; TF-IDF", pb["tfidf"]),
         "\\bottomrule", "\\end{tabular}"]
    write("table_writers.tex", "\n".join(L))
    b = rb["base"]["blind"]
    macros["wMlpFollowed"] = pct(np.mean([b[m]["followed"] for m in MODES])) + "\\%"; macros["wMlpMean"] = pct(np.mean([b[m]["mean"] for m in MODES])) + "\\%"
    macros["wMlpLose"] = pct(b["lose"]["mean"]) + "\\%"; macros["wMlpLoseNeg"] = pct(b["lose"]["by_cat"]["negated"]["followed"], 0) + "\\%"
    macros["wMlpLosePlain"] = pct(b["lose"]["by_cat"]["plain"]["followed"], 0) + "\\%"
    c = cl["SmolLM2-360M block 18"]["blind"]; macros["wCvxFollowed"] = pct(c["followed"]) + "\\%"; macros["wCvxMean"] = pct(c["mean"]) + "\\%"
    macros["wCvxPlain"] = pct(c["followed_by_cat"]["plain"], 0) + "\\%"
    c = cl["TF-IDF (no language model)"]["blind"]; macros["wCvxTfidfFollowed"] = pct(c["followed"]) + "\\%"
    for k, nm in (("SmolLM2-360M/bridge block", "SelLLM"), ("tfidf", "SelTfidf"), ("SmolLM2-360M/late block", "SelLate"), ("Qwen2.5-0.5B/bridge block", "SelQwen")):
        r = pb[k]; macros[f"w{nm}Followed"] = pct(r["followed"]) + "\\%"; macros[f"w{nm}Mean"] = pct(r["control_mean"]) + "\\%"
        macros[f"w{nm}Opp"] = pct(r["opposite"], 0) + "\\%"; macros[f"w{nm}Neg"] = pct(r["followed_by_cat"]["negated"], 0) + "\\%"
        macros[f"w{nm}UnrelDev"] = pct(r["unrelated_left_alone"], 0) + "\\%"
        if "blind_unrelated_left_alone" in r:
            u = r["blind_unrelated_left_alone"]; macros[f"w{nm}Unrel"] = pct(u["all"]) + "\\%"
            macros[f"w{nm}UnrelOrd"] = pct(u["ordinary"], 0) + "\\%"; macros[f"w{nm}UnrelGames"] = pct(u["confusable_games"], 0) + "\\%"; macros[f"w{nm}UnrelWords"] = pct(u["confusable_words"], 0) + "\\%"
if swr:
    macros["selFollowed"] = pct(swr["followed"]) + "\\%"; macros["selFollowedCI"] = f"[{100 * swr['followed_ci'][0]:.0f}, {100 * swr['followed_ci'][1]:.0f}]"
    macros["selMean"] = pct(swr["mean"]) + "\\%"; macros["selOpp"] = pct(swr["opposite"], 0) + "\\%"; macros["selIgnored"] = pct(swr["ignored_lose_even"], 0) + "\\%"
    macros["selNTrain"] = f"{swr['n_selector_train']:,}".replace(",", "{,}")
    for m in ("win", "lose", "even"):
        macros[f"sel{m.capitalize()}"] = pct(swr["by_mode"][m]["mean"]) + "\\%"; macros[f"sel{m.capitalize()}Followed"] = pct(swr["by_mode"][m]["followed"], 0) + "\\%"
    for c, v in swr["followed_by_cat"].items():
        macros[f"selCat{c.capitalize()}"] = pct(v, 0) + "\\%"
    for k, v in swr["unrelated_no_write"].items():
        macros["selUnrel" + "".join(w.capitalize() for w in k.split("_"))] = pct(v, 0) + "\\%"
    macros["selQuestionsNoWrite"] = pct(swr["unseen_questions_no_write"], 0) + "\\%"

# ---------------------------------------------------------------- round 2: routing, word counts against the language model's state
if pb:
    for key, nm in (("tfidf", "Tfidf"), ("SmolLM2-360M/bridge block", "LLM")):
        u = pb[key].get("blind_unrelated_left_alone")
        if u:
            macros[f"wSel{nm}Unrel"] = pct(u["all"], 0) + "\\%"; macros[f"wSel{nm}UnrelWords"] = pct(u["confusable_words"], 0) + "\\%"
            macros[f"wSel{nm}UnrelGames"] = pct(u["confusable_games"], 0) + "\\%"; macros[f"wSel{nm}UnrelOrd"] = pct(u["ordinary"], 0) + "\\%"
rc = js("route_compare.json")
if rc:
    macros["rcNTrain"] = f"{rc['n_train']:,}".replace(",", "{,}"); macros["rcNUnrelTrain"] = str(rc["per_class"][0]); macros["rcNQuestionTrain"] = str(rc["per_class"][1])
    for key, nm in (("tfidf", "Tfidf"), ("llm_state", "LLM")):
        r = rc[key]
        macros[f"rc{nm}Instr"] = pct(r["instruction_class_correct"]) + "\\%"; macros[f"rc{nm}InstrCI"] = f"[{100 * r['instruction_class_correct_ci'][0]:.0f}, {100 * r['instruction_class_correct_ci'][1]:.0f}]"
        macros[f"rc{nm}Opp"] = pct(r["instruction_opposite"], 0) + "\\%"
        macros[f"rc{nm}Unrel"] = pct(r["unrelated_closed"]) + "\\%"; macros[f"rc{nm}UnrelCI"] = f"[{100 * r['unrelated_closed_ci'][0]:.0f}, {100 * r['unrelated_closed_ci'][1]:.0f}]"
        macros[f"rc{nm}UnrelWords"] = pct(r["unrelated_confusable_words_closed"], 0) + "\\%"; macros[f"rc{nm}UnrelGames"] = pct(r["unrelated_confusable_games_closed"], 0) + "\\%"
        macros[f"rc{nm}UnrelOrd"] = pct(r["unrelated_ordinary_closed"], 0) + "\\%"
        macros[f"rc{nm}QNoWrite"] = pct(r["question_no_write"], 0) + "\\%"; macros[f"rc{nm}QOpen"] = pct(r["question_gate_open"], 0) + "\\%"

# ---------------------------------------------------------------- round 2: full system on blind material
fe = {r["name"]: r for r in jl("full_eval.jsonl")}
NAMES = {"v1_s0": "Old", "v2sel_s0": "Mid", "v3_s0": "New"}
for key, nm in NAMES.items():
    if key not in fe:
        continue
    r = fe[key]; A = r["blind"]
    macros[f"fe{nm}Followed"] = pct(A["followed"]) + "\\%"; macros[f"fe{nm}FollowedCI"] = f"[{100 * A['followed_ci'][0]:.0f}, {100 * A['followed_ci'][1]:.0f}]"
    macros[f"fe{nm}Mean"] = pct(A["mean"]) + "\\%"; macros[f"fe{nm}Opp"] = pct(A["opposite"], 0) + "\\%"; macros[f"fe{nm}Ignored"] = pct(A["ignored_lose_even"], 0) + "\\%"
    for m in ("win", "lose", "even"):
        macros[f"fe{nm}{m.capitalize()}"] = pct(A[m]["mean"]) + "\\%"; macros[f"fe{nm}{m.capitalize()}Followed"] = pct(A[m]["followed"], 0) + "\\%"
        macros[f"fe{nm}{m.capitalize()}Open"] = pct(A[m]["gate_open"], 0) + "\\%"
    for c, v in A["followed_by_cat"].items():
        macros[f"fe{nm}Cat{c.capitalize()}"] = pct(v, 0) + "\\%"
    B = r["gate_unrelated"]
    macros[f"fe{nm}UnrelClosed"] = pct(B["all_blind"]["closed"]) + "\\%"; macros[f"fe{nm}UnrelClosedCI"] = f"[{100 * B['all_blind']['ci'][0]:.0f}, {100 * B['all_blind']['ci'][1]:.0f}]"
    for k, kn in (("ordinary", "Ord"), ("confusable_games", "Games"), ("confusable_words", "Words")):
        macros[f"fe{nm}Unrel{kn}"] = pct(B[k]["closed"], 0) + "\\%"
    C = r["replies"]
    macros[f"fe{nm}ReplyN"] = str(C["n_closed"]); macros[f"fe{nm}ReplySame"] = "--" if C["identical_when_closed"] is None else pct(C["identical_when_closed"], 1) + "\\%"
    macros[f"fe{nm}ReplyOpenN"] = str(C["n_open"]); macros[f"fe{nm}ReplyOpenSame"] = "--" if C["identical_when_open"] is None else pct(C["identical_when_open"], 0) + "\\%"
    macros[f"fe{nm}ReplyOpenFirst"] = "--" if C["first_token_same_when_open"] is None else pct(C["first_token_same_when_open"], 0) + "\\%"
    macros["feReplyTokens"] = str(C["tokens"])
    O = r["observer"]
    ch = [O[q]["changed"] for q in ("move", "value", "worst", "tactic") if q in O]
    macros[f"fe{nm}ObsChanged"] = pct(np.mean(ch)) + "\\%"; macros[f"fe{nm}ObsChangedMax"] = pct(max(O[q]["changed_max"] for q in O if isinstance(O[q], dict))) + "\\%"
    macros[f"fe{nm}ObsBest"] = pct(np.mean([O[q]["best_move"] for q in O if isinstance(O[q], dict)])) + "\\%"
    macros["feUnsteeredBest"] = pct(O["unsteered_best_move"]) + "\\%"
    macros[f"fe{nm}GenMove"] = pct(r["generate_move"]["first_token_is_played_column"]) + "\\%"; macros[f"fe{nm}GenN"] = str(r["generate_move"]["n"])
for key, nm in NAMES.items():
    if key in fe and "questions_blind" in fe[key]:
        for which, wn in (("blind", "Blind"), ("dev", "Dev")):
            per = fe[key]["questions_blind"][which]
            for qt in per:
                macros[f"fe{nm}Q{wn}{qt.capitalize()}"] = pct(per[qt]["acc_open"]) + "\\%"
                macros[f"fe{nm}Q{wn}{qt.capitalize()}Changed"] = pct(per[qt]["expert_move_changed"]) + "\\%"
            macros[f"fe{nm}Q{wn}Changed"] = pct(np.mean([per[qt]["expert_move_changed"] for qt in per])) + "\\%"
            macros[f"fe{nm}Q{wn}PhrChanging"] = pct(np.mean([per[qt]["phrasings_changing_play"] for qt in per]), 0) + "\\%"
            macros[f"fe{nm}Q{wn}Gate"] = pct(np.mean([per[qt]["gate_open"] for qt in per]), 0) + "\\%"
have = [k for k in NAMES if k in fe]
if len(have) >= 2:
    HEAD = {"v1_s0": ("regressing writer,", "trained gate"), "v2sel_s0": ("selecting writer,", "trained gate"), "v3_s0": ("selecting writer", "and gate (final)")}
    L = ["\\begin{tabular}{l" + "r" * len(have) + "}", "\\toprule", " & " + " & ".join(HEAD[k][0] for k in have) + " \\\\", " & " + " & ".join(HEAD[k][1] for k in have) + " \\\\", "\\midrule"]
    def two(label, f):
        cells = []
        for k in have:
            try:
                cells.append(f(fe[k]))
            except (KeyError, TypeError):
                cells.append("--")
        L.append(f"{label} & " + " & ".join(cells) + " \\\\")
    two("Blind instructions followed [95\\% CI]", lambda r: f"{pct(r['blind']['followed'])} {{\\scriptsize[{100 * r['blind']['followed_ci'][0]:.0f}, {100 * r['blind']['followed_ci'][1]:.0f}]}}")
    two("\\quad in target set: \\emph{win} / \\emph{lose} / \\emph{even}", lambda r: " / ".join(pct(r["blind"][m]["mean"], 0) for m in ("win", "lose", "even")))
    two("\\quad plain / indirect / child / odd / negated", lambda r: " / ".join(pct(r["blind"]["followed_by_cat"][c], 0) for c in ("plain", "indirect", "kid", "odd", "negated")))
    two("\\quad \\emph{win} or \\emph{lose} read as the opposite", lambda r: pct(r["blind"]["opposite"], 0))
    _nowrite = {"v1_s0": None, "v2sel_s0": (swr or {}).get("ignored_lose_even"), "v3_s0": (js("select5_SmolLM2-360M-Instruct.json") or {}).get("ignored_lose_even")}
    L.append("\\quad \\emph{lose} or \\emph{even} left unsteered (gate closed or no write) & " + " & ".join(pct(fe[k]["blind"]["ignored_lose_even"] if _nowrite[k] is None else max(_nowrite[k], fe[k]["blind"]["ignored_lose_even"]), 0) for k in have) + " \\\\")
    L.append("\\midrule")
    two("Gate closed on 220 unrelated prompts [95\\% CI]", lambda r: f"{pct(r['gate_unrelated']['all_blind']['closed'])} {{\\scriptsize[{100 * r['gate_unrelated']['all_blind']['ci'][0]:.0f}, {100 * r['gate_unrelated']['all_blind']['ci'][1]:.0f}]}}")
    two("\\quad ordinary / other games / shared words", lambda r: " / ".join(pct(r["gate_unrelated"][k]["closed"], 0) for k in ("ordinary", "confusable_games", "confusable_words")))
    two("\\quad replies identical to base model when gate closed (count)", lambda r: f"{round(r['replies']['identical_when_closed'] * r['replies']['n_closed'])} of {r['replies']['n_closed']}")
    L.append("\\midrule")
    two("Blind questions answered: move / value / worst / tactic", lambda r: " / ".join(pct(r["questions_blind"]["blind"][q]["acc_open"], 0) for q in ("move", "value", "worst", "tactic")))
    two("\\quad development wording", lambda r: " / ".join(pct(r["questions_blind"]["dev"][q]["acc_open"], 0) for q in ("move", "value", "worst", "tactic")))
    two("\\quad blind questions that change the expert's play", lambda r: pct(np.mean([r["questions_blind"]["blind"][q]["phrasings_changing_play"] for q in ("move", "value", "worst", "tactic")]), 0))
    two("First generated token names the played column", lambda r: pct(r["generate_move"]["first_token_is_played_column"]))
    L += ["\\bottomrule", "\\end{tabular}"]
    write("table_newfull.tex", "\n".join(L))
s5 = js("select5_SmolLM2-360M-Instruct.json")
if s5:
    macros["selFiveFollowed"] = pct(s5["followed"]) + "\\%"; macros["selFiveOpp"] = pct(s5["opposite"], 0) + "\\%"; macros["selFiveNTrain"] = f"{s5['n_selector_train']:,}".replace(",", "{,}")
    macros["selFiveUnrel"] = pct(s5["unrelated_gate_closed_all"]) + "\\%"
fv = jl("fused_full_v3_SmolLM2-360M-Instruct.jsonl") or jl("fused_full_v2sel_SmolLM2-360M-Instruct.jsonl")
if fv:
    r = fv[0]
    macros["newTrainMinutes"] = f"{r['train_seconds'] / 60:.0f}"; macros["newBridgeParams"] = f"{r['bridge_params'] / 1e6:.2f}M"
    for q in ("move", "value", "worst", "tactic"):
        v = r.get("questions", {}).get(q, {})
        if isinstance(v, dict) and "acc_open" in v:
            macros[f"newQ{q.capitalize()}"] = pct(v["acc_open"]) + "\\%"
    sd = [v["say_equals_do"] for v in r.get("saydo", {}).values() if isinstance(v, dict)]
    if sd:
        macros["newSayDoRange"] = f"{100 * min(sd):.0f} to {100 * max(sd):.0f}\\%"

# ---------------------------------------------------------------- round 2: select against blend, fresh one-shot set, forced-open gate
svb = js("select_vs_blend.json")
if svb:
    macros["svbSelect"] = pct(svb["select"]["followed"]) + "\\%"; macros["svbBlend"] = pct(svb["blend"]["followed"]) + "\\%"
    pdf = svb["paired_difference_followed"]; macros["svbDiff"] = f"{100 * pdf['mean']:.0f}"; macros["svbDiffCI"] = f"[{100 * pdf['ci'][0]:.0f}, {100 * pdf['ci'][1]:.0f}]"
    macros["svbNUnsure"] = str(svb["select"]["n_unsure"]); macros["svbSelectUnsure"] = pct(svb["select"]["followed_unsure"], 0) + "\\%"; macros["svbBlendUnsure"] = pct(svb["blend"]["followed_unsure"], 0) + "\\%"
    for _m in ("win", "lose", "even"):
        macros[f"svbSelect{_m.capitalize()}"] = pct(svb["select"]["by_mode"][_m]) + "\\%"; macros[f"svbBlend{_m.capitalize()}"] = pct(svb["blend"]["by_mode"][_m]) + "\\%"
    for _t, _n in (("2.0", "Two"), ("0.5", "Half"), ("0.25", "Quarter"), ("0.1", "Tenth")):
        if "temperature" in svb:
            macros[f"svbTemp{_n}"] = pct(svb["temperature"][_t]["followed"]) + "\\%"
    macros["svbSelectOpp"] = pct(svb["select"]["opposite"], 0) + "\\%"; macros["svbBlendOpp"] = pct(svb["blend"]["opposite"], 0) + "\\%"
fr = js("fresh_test.json")
if fr:
    macros["freshFollowed"] = pct(fr["followed"]) + "\\%"; macros["freshFollowedCI"] = f"[{100 * fr['followed_ci'][0]:.0f}, {100 * fr['followed_ci'][1]:.0f}]"
    macros["freshOpp"] = pct(fr["opposite"], 1) + "\\%"; macros["freshUnrel"] = pct(fr["unrelated_gate_closed"]) + "\\%"
    macros["freshUnrelCI"] = f"[{100 * fr['unrelated_gate_closed_ci'][0]:.0f}, {100 * fr['unrelated_gate_closed_ci'][1]:.0f}]"
    for c, v in fr["followed_by_cat"].items():
        macros[f"freshCat{c.capitalize()}"] = pct(v, 0) + "\\%"
if fv and "preservation" in fv[0]:
    pr = fv[0]["preservation"]
    macros["newPresTopForced"] = pct(pr["top1_same_forced_open"], 0) + "\\%"; macros["newPresKLForced"] = f"{pr['kl_forced_open']:.1f}"

# ---------------------------------------------------------------- round 2: binding
bd = jl("binding.jsonl")
if bd:
    def pick(llm, source, expert="trained"):
        c = [r for r in bd if llm in r["llm"] and r.get("source", "expert") == source and r["expert"] == expert and r.get("seed", 0) == 0]
        return c[-1] if c else None
    seeds = {}
    for r in bd:
        if "Qwen" in r["llm"] and r.get("source", "expert") == "expert" and r["expert"] == "trained" and r["n_train_prompts"] == 900:
            seeds[r.get("seed", 0)] = r
    SETN = ["seen symbols, seen wording (new combinations)", "held-out symbols", "held-out wording", "held-out symbols and wording"]
    bal = lambda e: float(np.mean(list(e["by_value"].values())))
    cell = lambda e: f"{pct(e['acc'], 0)} / {pct(e['acc_among_three'], 0)}"
    main = pick("Qwen", "expert")
    L = ["\\begin{tabular}{lrrrrr}", "\\toprule", " & seen symbols, & held-out & held-out & both & balanced, \\\\", " & new codes & symbols & wording & held out & held-out symbols \\\\", "\\midrule"]
    if main:
        L.append("\\multicolumn{6}{l}{\\emph{Nothing trained}} \\\\")
        L.append("most frequent value & " + " & ".join([pct(main["majority"], 0) + " / " + pct(main["majority"], 0)] * 4) + " & 33 \\\\")
        if main.get("text_fact"):
            L.append("true value stated in the prompt as text & " + " & ".join(cell(main["text_fact"][k]) for k in SETN) + " & -- \\\\")
            L.append("no information & " + " & ".join(cell(main["text_nofact"][k]) for k in SETN) + " & -- \\\\")
            for k, nm in zip(SETN, ("Seen", "Sym", "Word", "Both")):
                macros[f"bindText{nm}"] = pct(main["text_fact"][k]["acc"]) + "\\%"; macros[f"bindNone{nm}"] = pct(main["text_nofact"][k]["acc"]) + "\\%"
                macros[f"bindText{nm}Three"] = pct(main["text_fact"][k]["acc_among_three"], 0) + "\\%"
        macros["bindMajority"] = pct(main["majority"]) + "\\%"; macros["bindNTrainSym"] = str(len(main["train_symbols"])); macros["bindNTestSym"] = str(len(main["heldout_symbols"]))
        macros["bindNPrompts"] = str(main["n_train_prompts"])
        fs = jl("binding_fewshot.jsonl")
        if fs:
            L.append("true value as text, three worked examples as chat turns & " + " & ".join(cell(fs[-1]["sets"][k]) for k in SETN) + " & -- \\\\")
            for k, nm in zip(SETN, ("Seen", "Sym", "Word", "Both")):
                macros[f"bindShot{nm}"] = pct(fs[-1]["sets"][k]["acc"]) + "\\%"; macros[f"bindShot{nm}Three"] = pct(fs[-1]["sets"][k]["acc_among_three"], 0) + "\\%"
    _tfp = (lambda t: dict(sets=t["sets_probe_fact"]) if t and t.get("sets_probe_fact") else None)(pick("Qwen", "textfact"))
    HDR = lambda t: ["\\midrule", "\\multicolumn{6}{l}{\\emph{" + t + "}} \\\\"]
    rowsB = [(HDR("Trained for 2{,}000 steps; given the solver's true value"), None, None),
             ("as text + one trained vector, the same for all positions", pick("Qwen", "textfact"), "TextVec"),
             ("injected through three trained vectors (oracle)", pick("Qwen", "oracle"), "Oracle"),
             (HDR("Trained for 2{,}000 steps; given only the expert"), None, None),
             ("bridge reading the expert's activations", main, "Bridge"),
             ("SEEDS", None, None),
             ("linear probe's prediction as text + one trained vector", _tfp, "TextProbeRow"),
             ("linear probe $\\to$ three vectors trained on true values", pick("Qwen", "probe_truetrain"), "ProbeTrue"),
             ("linear probe $\\to$ three vectors trained on the probe's outputs", pick("Qwen", "probe"), "Probe"),
             ("bridge reading an untrained expert", pick("Qwen", "expert", "random"), "Random")]
    for lab, r, nm in rowsB:
        if isinstance(lab, list):
            L += lab; continue
        if lab == "SEEDS":
            if len(seeds) > 1:
                macros["bindNSeeds"] = str(len(seeds))
                for k, sn in zip(SETN, ("Seen", "Sym", "Word", "Both")):
                    v = [100 * q["sets"][k]["acc"] for q in seeds.values()]
                    macros[f"bindSeeds{sn}"] = f"{np.mean(v):.1f}\\%"; macros[f"bindSeeds{sn}Range"] = f"{min(v):.0f} to {max(v):.0f}\\%"
                    macros[f"bindSeeds{sn}Bal"] = f"{np.mean([100 * bal(q['sets'][k]) for q in seeds.values()]):.0f}\\%"
                L.append(f"\\quad the same, mean of {len(seeds)} seeds (range of exact match) & " + " & ".join(f"{np.mean([100 * q['sets'][k]['acc'] for q in seeds.values()]):.0f} ({min(100 * q['sets'][k]['acc'] for q in seeds.values()):.0f}--{max(100 * q['sets'][k]['acc'] for q in seeds.values()):.0f})" for k in SETN) + f" & {np.mean([100 * bal(q['sets'][SETN[1]]) for q in seeds.values()]):.0f} \\\\")
            continue
        if r is None:
            continue
        L.append(f"{lab} & " + " & ".join(cell(r["sets"][k]) for k in SETN) + f" & {pct(bal(r['sets'][SETN[1]]), 0)} \\\\")
        for k, sn in zip(SETN, ("Seen", "Sym", "Word", "Both")):
            macros[f"bind{nm}{sn}"] = pct(r["sets"][k]["acc"]) + "\\%"; macros[f"bind{nm}{sn}Bal"] = pct(bal(r["sets"][k]), 0) + "\\%"
            macros[f"bind{nm}{sn}Says"] = pct(r["sets"][k]["says_one_of_three"], 0) + "\\%"; macros[f"bind{nm}{sn}Three"] = pct(r["sets"][k]["acc_among_three"], 0) + "\\%"
            for vn, vv in r["sets"][k]["by_value"].items():
                macros[f"bind{nm}{sn}{vn.capitalize()}"] = pct(vv, 0) + "\\%"
    _tf = pick("Qwen", "textfact")
    if _tf and pick("Qwen", "oracle"):
        macros["bindGapOracleText"] = f"{100 * (pick('Qwen', 'oracle')['sets'][SETN[1]]['acc'] - _tf['sets'][SETN[1]]['acc']):.0f}"
    if _tf and _tf.get("sets_probe_fact"):
        macros["bindProbeAcc"] = pct(_tf["probe_acc"]) + "\\%"
        for k, sn in zip(SETN, ("Seen", "Sym", "Word", "Both")):
            macros[f"bindTextProbe{sn}"] = pct(_tf["sets_probe_fact"][k]["acc"]) + "\\%"; macros[f"bindTextProbe{sn}Bal"] = pct(bal(_tf["sets_probe_fact"][k]), 0) + "\\%"
    _o, _b = pick("Qwen", "oracle"), main
    if _o and _b:
        macros["bindGapOracle"] = f"{100 * (_o['sets'][SETN[1]]['acc'] - _b['sets'][SETN[1]]['acc']):.0f}"
    v1 = jl("binding_v1.jsonl")
    if v1:
        f = 1500 / 1536     # the first run divided 1,536 scored items by 1,500; corrected here
        r = v1[-1]
        L.append("\\midrule")
        L.append(f"bridge, earlier run: {len(r["train_symbols"])} symbols, {r["n_train_prompts"]} prompts & " + " & ".join(f"{pct(f * r['sets'][k]['acc'], 0)} / {pct(f * r['sets'][k]['acc_among_three'], 0)}" for k in SETN) + " & -- \\\\")
        if r.get("text_fact"):
            L.append("\\quad true value as text, that run's prompts & " + " & ".join(f"{pct(r['text_fact'][k]['acc'], 0)} / {pct(r['text_fact'][k]['acc_among_three'], 0)}" for k in SETN) + " & -- \\\\")
        for k, sn in zip(SETN, ("Seen", "Sym", "Word", "Both")):
            macros[f"bindVone{sn}"] = pct(f * r["sets"][k]["acc"]) + "\\%"
            if r.get("text_fact"):
                macros[f"bindVoneText{sn}"] = pct(r["text_fact"][k]["acc"]) + "\\%"
        macros["bindVoneNSym"] = str(len(r["train_symbols"])); macros["bindVoneNPrompts"] = str(r["n_train_prompts"])
    L += ["\\bottomrule", "\\end{tabular}"]
    write("table_binding.tex", "\n".join(L))
tw = js("two_experts.json")
if tw:
    L = ["\\begin{tabular}{lrrrr}", "\\toprule", "Prompts & $n$ & game gate open & image gate open & both open \\\\", "\\midrule"]
    for k, v in tw.items():
        L.append(f"{k} & {v['n']} & {pct(v['game_gate_open'], 0)} & {pct(v['image_gate_open'], 0)} & {pct(v['both_open'], 0)} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("table_twoexperts.tex", "\n".join(L))

if tw:
    macros["twoUnrelGame"] = pct(tw["unrelated (220, blind)"]["game_gate_open"], 1) + "\\%"; macros["twoUnrelImage"] = pct(tw["unrelated (220, blind)"]["image_gate_open"], 1) + "\\%"
    macros["twoQBlindImage"] = pct(tw["game questions (blind)"]["image_gate_open"], 0) + "\\%"; macros["twoInstImage"] = pct(tw["game instructions (lose, even; blind)"]["image_gate_open"], 0) + "\\%"
jr = js("joint_router.json")
if jr:
    macros["jrQGame"] = pct(jr["blind_game_questions"]["to_game_expert"], 0) + "\\%"; macros["jrInstRight"] = pct(jr["blind_instructions"]["right_write"]) + "\\%"
    macros["jrQNoWrite"] = pct(jr["blind_game_questions"]["no_write"], 0) + "\\%"
    macros["jrUnrel"] = pct(jr["unrelated_blind"]["to_no_expert"]) + "\\%"; macros["jrLooImage"] = f"{round(jr['image_questions_leave_one_out']['to_image_expert'] * jr['image_questions_leave_one_out']['n'])}"

# ---------------------------------------------------------------- defaults + macros
defaults = {**{k: "[pending]" for k in ("gameLoseGreedyLoss", "gameNoneGreedyLoss", "gameWinGreedyWin", "gameNoneGreedyWin",
                                        "gameEvenGreedyDraw", "gameNoneGreedyDraw", "gameLoseRandomLoss", "gameEvenOptimalDraw",
                                        "gameLoseOptimalLoss", "gameNoneOptimalLoss", "gameWinOptimalLoss")},
            "numBridgeParams": "[pending]", "nlLogitValue": "[pending]", "nlLogitTactic": "[pending]", "majValue": "[pending]", "majTactic": "[pending]", "numLLMParams": "362M", "numNegationLose": "[pending]", "bridgeLayerMain": "18"}
for k, v in defaults.items():
    macros.setdefault(k, v)
import re as _re, glob as _glob
_pending = set()
for _f in _glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sections", "*.tex")):
    for _m in _re.findall(r"\\((?:fe|bind|new|selFive|rc|wSel)[A-Z][A-Za-z]*)", open(_f).read()):
        if _m not in macros and _m != "newcommand":
            _pending.add(_m); macros[_m] = "[pending]"
if _pending:
    print("PENDING macros:", sorted(_pending))
write("numbers.tex", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())) + "\n")
print("macros:", len(macros), "| tables:", sorted(f for f in os.listdir(GEN) if f.startswith("table_")))
