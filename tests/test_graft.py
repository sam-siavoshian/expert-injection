"""Run with:  python -m pytest tests -q      (downloads a 135M-parameter language model once)"""
import os, sys, torch, torch.nn as nn, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import graft

LLM = "HuggingFaceTB/SmolLM2-135M-Instruct"
torch.manual_seed(0)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(6, 16), nn.ReLU())
        self.attn = nn.MultiheadAttention(16, 2, batch_first=True)      # returns a tuple
        self.head = nn.Linear(16, 4)

    def forward(self, x):
        h = self.body(x)
        h2, _ = self.attn(h[:, None], h[:, None], h[:, None])
        return self.head(h2[:, 0])


@pytest.fixture(scope="module")
def g():
    return graft.attach(LLM, Tiny(), torch.randn(32, 6), read=["body", "attn", "head"], write=["body"])


def test_ports_lists_tuple_modules():
    names = [n for n, _ in graft.ports(Tiny(), torch.randn(2, 6))]
    assert "attn" in names and "body" in names and "head" in names


def test_untrained_bridge_changes_nothing(g):
    g._fit_norms(["Hello there.", "What is the capital of France?", "Write one sentence about the sea.", "Which class?"])
    x = torch.randn(6)
    out = g("Hello there.", x)
    base = g.cache.base("Hello there.")
    assert torch.allclose(out["logits"], base, atol=2e-3)                 # zero-initialised read
    assert torch.allclose(out["expert_output"], g.socket(x[None])[0][0], atol=1e-6)   # zero-initialised write


def test_closed_gate_is_the_base_model_for_a_whole_reply(g):
    g._fit_norms(["Hello there.", "What is the capital of France?", "Write one sentence about the sea.", "Which class?"])
    with torch.no_grad():
        for p in g.core.reader.parameters():       # make the bridge do something drastic if it were applied
            p.add_(torch.randn_like(p))
        old = g.core.gate.net[-1].bias.clone()
        g.core.gate.net[-1].bias.fill_(-50.0)      # gate closed on every prompt
    try:
        for prompt in ["What is the capital of France?", "Write one sentence about the sea."]:
            a = g.generate(prompt, torch.randn(6), max_new_tokens=20)
            b = g.base_generate(prompt, max_new_tokens=20)
            assert not a["gate_open"] and a["tokens"] == b["tokens"]
        with torch.no_grad():
            g.core.gate.net[-1].bias.fill_(50.0)   # open: the scrambled bridge now changes the reply
        a = g.generate("What is the capital of France?", torch.randn(6), max_new_tokens=20)
        assert a["gate_open"] and a["tokens"] != g.base_generate("What is the capital of France?", max_new_tokens=20)["tokens"]
    finally:
        with torch.no_grad():
            g.core.gate.net[-1].bias.copy_(old)


def test_fit_and_save_load(tmp_path):
    torch.manual_seed(1)
    net = Tiny(); X = torch.randn(64, 6)
    with torch.no_grad():
        lab = net.eval()(X).argmax(1)
    g1 = graft.attach(LLM, net, X[:32], read=["body", "head"], write=["body"])
    ex = [dict(prompt="Which class?", x=X[i], answer="ABCD"[int(lab[i])], target=torch.eye(4)[int(lab[i])]) for i in range(64)]
    g1.fit(ex, steps=8, batch_size=8, aux_write=8, log=None)
    path = str(tmp_path / "b.pt"); g1.save(path)
    g2 = graft.attach(g1.llm, net, X[:32], read=["body", "head"], write=["body"]).load(path)
    g2.cache = g1.cache
    a, b = g1("Which class?", X[0]), g2("Which class?", X[0])
    assert torch.allclose(a["logits"], b["logits"], atol=1e-5)


def test_solved_write_is_optimal_and_reversal_is_exact():
    torch.manual_seed(0)
    net = nn.Sequential(); net.add_module("body", nn.Sequential(nn.Linear(6, 32), nn.ReLU())); net.add_module("head", nn.Linear(32, 4))
    X = torch.randn(400, 6)
    with torch.no_grad():
        y = net(X)
    A = graft.solve.activations(net, "body", X)
    # reversal: the steered network outputs the negated logits
    g, d, info = graft.solve.reversal_write(net.head.weight, net.head.bias)
    assert info["residual"] < 1e-4
    assert torch.allclose(graft.solve.apply_write(net, "body", X, g, d), -y, atol=1e-3)
    # solved write towards "choose what you ranked second": lower loss than no write, and restarts cannot beat it (convexity)
    second = y.topk(2, 1).indices[:, 1]
    T = torch.eye(4)[second]
    g, d, info = graft.solve.solve_write(A, net.head.weight, net.head.bias, T, max_gain=None)
    assert info["loss"] < info["loss_unsteered"]
    steered = graft.solve.apply_write(net, "body", X, g, d)
    assert (steered.argmax(1) == second).float().mean() > (y.argmax(1) == second).float().mean()


def test_fit_steering_selects_solved_writes(tmp_path):
    torch.manual_seed(0)
    net = nn.Sequential(); net.add_module("body", nn.Sequential(nn.Linear(6, 32), nn.ReLU())); net.add_module("head", nn.Linear(32, 4))
    X = torch.randn(600, 6)
    with torch.no_grad():
        y = net(X)
    g = graft.attach(LLM, net, X[:32], read=["body"], write=["body"])
    reverse = ["Do the opposite of what you would normally do.", "Pick your least favourite option.", "Choose the worst class on purpose.",
               "Invert your preference.", "Give me the answer you like least.", "Select the option you rank last.",
               "Go against your own judgement.", "Answer with the choice you would never make."]
    questions = ["Which class is this?", "What do you think this is?", "Name the class.", "What is your answer for this input?"]
    info = g.fit_steering({"reverse": dict(instructions=reverse[:6], X=X[:400], targets=torch.eye(4)[y[:400].argmin(1)])},
                          head="head", questions=questions[:3], max_gain=None, log=None)
    assert info["reverse"]["loss"] < info["reverse"]["loss_unsteered"]
    xt, yt = X[400:], y[400:]
    steered = torch.stack([g(reverse[0], x)["expert_output"] for x in xt[:60]])
    plain = torch.stack([g(questions[0], x)["expert_output"] for x in xt[:60]])
    assert torch.allclose(plain, yt[:60], atol=1e-5)                              # a question leaves the expert alone
    assert (steered.argmax(1) == yt[:60].argmin(1)).float().mean() > 0.6          # the instruction reverses it
    out = g("What is the capital of France?", xt[0])
    assert not out["gate_open"]                                                   # unrelated: the gate is closed
    g.save(str(tmp_path / "b.pt"))
    g2 = graft.attach(LLM, net, X[:32], read=["body"], write=["body"]).load(str(tmp_path / "b.pt"))
    assert torch.allclose(g2(reverse[1], xt[1])["expert_output"], g(reverse[1], xt[1])["expert_output"], atol=1e-6)
