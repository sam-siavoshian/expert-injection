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


def test_gated_write_expresses_a_conditional_behaviour():
    """Reverse the decision only on inputs with a hidden property: a fixed write cannot, a write gated by the property can."""
    torch.manual_seed(0)
    net = nn.Sequential(); net.add_module("body", nn.Sequential(nn.Linear(6, 32), nn.Tanh())); net.add_module("head", nn.Linear(32, 2))
    X = torch.randn(600, 6)
    with torch.no_grad():
        y = net(X)
    A = graft.solve.activations(net, "body", X); W, b = net.head.weight, net.head.bias
    flag = X[:, 0] > 0                                               # the property; here given, in use the output of a probe
    want = torch.where(flag, 1 - y.argmax(1), y.argmax(1)); T = torch.eye(2)[want]
    g, d, _ = graft.solve.solve_write(A, W, b, T, max_gain=None, offset=True, l2=1e-6)
    fixed = (((A * (1 + g) + d) @ W.T + b).argmax(1) == want).float().mean()
    gates = torch.stack([torch.ones(len(X)), flag.float()], 1)
    G, D, info = graft.solve.solve_gated_write(A, W, b, T, gates, l2=1e-6)
    gated = ((graft.solve.apply_gated_write(A, G, D, gates) @ W.T + b).argmax(1) == want).float().mean()
    assert info["loss"] < info["loss_unsteered"] and gated > 0.95 and gated > fixed + 0.1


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


def test_fit_answers_needs_no_gradient_training(tmp_path):
    torch.manual_seed(0)
    net = nn.Sequential(); net.add_module("body", nn.Sequential(nn.Linear(6, 32), nn.ReLU())); net.add_module("head", nn.Linear(32, 4))
    X = torch.randn(800, 6)
    with torch.no_grad():
        y = net(X)
    g = graft.attach(LLM, net, X[:32], read=["body"], write=["body"])
    reverse = ["Do the opposite of what you would normally do.", "Pick your least favourite option.", "Choose the worst class on purpose.",
               "Invert your preference.", "Give me the answer you like least.", "Select the option you rank last."]
    which = ["Which class is this?", "What do you think this is?", "Name the class.", "What is your answer for this input?", "Tell me the class you pick."]
    sure = ["Are you sure about that?", "Is this an easy one for you?", "How confident are you, is it clear?", "Is the answer obvious here?", "Would you bet on it?"]
    g.fit_steering({"reverse": dict(instructions=reverse, X=X[:400], targets=torch.eye(4)[y[:400].argmin(1)])},
                   head="head", questions=which[:4] + sure[:4], max_gain=None, log=None)
    top2 = y.topk(2, 1).values
    clear = ((top2[:, 0] - top2[:, 1]) > 0.3).long()          # a property of the input that the arg-max does not show
    info = g.fit_answers({"which": dict(prompts=which[:4], answers=["A", "B", "C", "D"], X=X[:600], labels="output"),
                          "sure": dict(prompts=sure[:4], answers=["no", "yes"], X=X[:600], labels=clear[:600])}, log=None)
    assert info["sure"] > 0.8
    hit_w = hit_s = 0
    for i in range(600, 660):
        a = g(which[4], X[i]); b = g(sure[4], X[i])
        hit_w += a.get("answer") == "ABCD"[int(y[i].argmax())]
        hit_s += b.get("answer") == ["no", "yes"][int(clear[i])]
    assert hit_w == 60 and hit_s > 45
    out = g.generate(which[0], X[700], max_new_tokens=3)
    assert out["answer"] == "ABCD"[int(y[700].argmax())] and out["tokens"][0] == g.llm.first_token(out["answer"])
    closed = g.generate("What is the capital of France?", X[700], max_new_tokens=8)
    assert "answer" not in closed and closed["tokens"] == g.base_generate("What is the capital of France?", max_new_tokens=8)["tokens"]
    rev = g(reverse[0], X[701])
    assert "answer" not in rev                                  # an instruction is not a question
    g.save(str(tmp_path / "a.pt"))
    g2 = graft.attach(LLM, net, X[:32], read=["body"], write=["body"]).load(str(tmp_path / "a.pt"))
    assert g2(sure[4], X[650]).get("answer") == g(sure[4], X[650]).get("answer")


def test_write_below_the_last_layer(tmp_path):
    """A behaviour the last layer cannot express: a write at an earlier port, fitted through the expert only."""
    torch.manual_seed(0)
    net = nn.Sequential(); net.add_module("low", nn.Sequential(nn.Linear(6, 24), nn.Tanh())); net.add_module("body", nn.Sequential(nn.Linear(24, 32), nn.ReLU())); net.add_module("head", nn.Linear(32, 4))
    other = nn.Sequential(nn.Linear(6, 24), nn.Tanh(), nn.Linear(24, 32), nn.ReLU(), nn.Linear(32, 4))       # the behaviour to imitate
    X = torch.randn(1200, 6)
    with torch.no_grad():
        y0 = net(X); target = torch.softmax(4 * other(X), 1)
    w = graft.solve.fit_port_write(net, ["low", "body"], X[:800], target[:800], epochs=30, lr=2e-2, batch=100)
    assert w["_info"]["loss_last_epoch"] < w["_info"]["loss_first_batch"] and not w["_info"]["convex"]
    g = graft.attach(LLM, net, X[:32], read=["body"], write=["low", "body"])
    imitate = ["Behave like the other model.", "Act the way the second network would.", "Copy the other system's choices.",
               "Answer as the other model does.", "Imitate the second model.", "Do what the other network would do."]
    which = ["Which class is this?", "What do you think this is?", "Name the class.", "What is your answer for this input?"]
    g.fit_steering({"imitate": dict(instructions=imitate[:5], write=w)}, head="head", port="body", questions=which, log=None)
    kl = lambda z: float((target[800:] * (target[800:].clamp(min=1e-9).log() - torch.log_softmax(z, 1))).sum(1).mean())
    with torch.no_grad():
        steered = torch.stack([g(imitate[5], x)["expert_output"] for x in X[800:900]])
    assert g(imitate[5], X[800])["selected"] == "imitate"
    k0 = float((target[800:900] * (target[800:900].clamp(min=1e-9).log() - torch.log_softmax(y0[800:900], 1))).sum(1).mean())
    k1 = float((target[800:900] * (target[800:900].clamp(min=1e-9).log() - torch.log_softmax(steered, 1))).sum(1).mean())
    assert k1 < k0                                                             # the unseen instruction moves the expert toward the target
    assert torch.allclose(g(which[0], X[800])["expert_output"], y0[800], atol=1e-5)          # a question leaves it alone
    assert torch.allclose(net(X[800:801])[0], y0[800], atol=1e-6)              # and the expert itself is unchanged
    g.save(str(tmp_path / "w.pt"))
    g2 = graft.attach(LLM, net, X[:32], read=["body"], write=["low", "body"]).load(str(tmp_path / "w.pt"))
    assert torch.allclose(g2(imitate[5], X[801])["expert_output"], g(imitate[5], X[801])["expert_output"], atol=1e-6)
