import numpy as np
from study.seedleak import auc, plant, remove, token_scores


def test_scores_find_tokens_only_after_the_start_is_removed():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 64)) * np.linspace(0.5, 2, 64)
    hit = np.arange(20)
    start = rng.uniform(-1, 1, (8, 64))
    change = 0.02 * rng.normal(size=(8, 20)) @ (x[hit] / np.sqrt((x ** 2).mean(0)))
    after = token_scores([remove(start + change, start)], x)
    before = token_scores([start + change], x)
    assert auc(after[hit], after[100:]) > 0.9 > 0.7 > auc(before[hit], before[100:])


def test_remove_undoes_a_shrunken_start_and_auc_is_a_probability():
    s = np.random.default_rng(1).normal(size=(4, 9))
    assert np.allclose(remove(0.97 * s, s), 0)
    assert auc([2, 3], [0, 1]) == 1 and auc([1], [1]) == 0.5 and auc([0], [1]) == 0


def test_plant_inserts_each_word_the_stated_number_of_times_and_keeps_the_text():
    rows = [[1, 2, 3, 4] for _ in range(30)]
    out = plant(rows, {77: 4, 88: 16}, np.random.default_rng(2))
    flat = [t for r in out for t in r]
    assert flat.count(77) == 4 and flat.count(88) == 16
    assert [[t for t in r if t < 50] for r in out] == rows and all(r[0] == 1 for r in out)


def test_first_layer_change_of_a_real_lora_step_points_at_the_tokens_it_read():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from study.seedleak import PROJ, add_lora, drop_lora
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=400, hidden_size=48, intermediate_size=64, num_hidden_layers=2, head_dim=12,
                                         num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False))
    ids = torch.randint(0, 10, (4, 20))        # only tokens 0 to 9 are read: far fewer than the 48 dimensions
    plain = model(ids).logits.detach()
    params = add_lora(model, 8, 8, 3407)
    att = model.model.layers[0].self_attn
    start = [getattr(att, p).start.copy() for p in PROJ]
    assert torch.allclose(model(ids).logits, plain)                    # B is zero: nothing changes before training
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=0.01)
    for _ in range(20):
        model(input_ids=ids, labels=ids).loss.backward(); opt.step(); opt.zero_grad()
    with torch.no_grad():
        x = model.model.layers[0].input_layernorm(model.model.embed_tokens.weight).double().numpy()
    s = token_scores([remove(getattr(att, p).A.detach().double().numpy(), a) for p, a in zip(PROJ, start)], x)
    assert auc(s[:10], s[10:]) > 0.75
    drop_lora(model)
    assert torch.equal(model(ids).logits, plain)
    add_lora(model, 8, 8, 3407)                                        # the same seed gives the same start
    assert all(np.array_equal(getattr(model.model.layers[0].self_attn, p).start, a) for p, a in zip(PROJ, start))
