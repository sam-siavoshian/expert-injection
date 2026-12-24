"""Tables and numbers for the interface study (reading, writing, routing, assembled systems).  Run after make_tables.py and
make_tables_chess.py; writes generated/v2_numbers.tex and generated/table_*.tex.  Anything whose result file is missing is
printed as "[pending]" so that the paper still builds."""
import json, os, re, glob
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); GEN = os.path.join(HERE, "generated"); os.makedirs(GEN, exist_ok=True)
def js(name):
    p = os.path.join(ROOT, "results", name)
    return json.load(open(p)) if os.path.exists(p) else None
def write(name, lines): open(os.path.join(GEN, name), "w").write("\n".join(lines) + "\n")
P = "[pending]"
def pc(x, d=1): return P if x is None else f"{100 * x:.{d}f}"
def pcs(x, d=1): return P if x is None else f"{100 * x:.{d}f}\\%"
def ci(c, d=0): return P if c is None else f"[{100 * c[0]:.{d}f},\\,{100 * c[1]:.{d}f}]"
def get(d, *path):
    for k in path:
        if not isinstance(d, dict) or k not in d: return None
        d = d[k]
    return d
M = {}
BOLDLIM = "\\textbf{iteration limit}"
def sci(x):
    m, e = f"{x:.0e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$"

# ------------------------------------------------------------------ reading
TR, TC, CC, MC, LB = js("tweets_read_write.json"), js("tweets_controls.json"), js("c4_read_controls.json"), js("chess_read_controls.json"), js("llm_baselines.json")
TASKS = ("emotion", "irony", "offensive"); CQ = ("value", "engine", "weaker")
llm_read = lambda t: get(LB, "read", "Qwen2.5-3B-Instruct", t, "balanced")
def tw(reader, t):
    if reader in ("input_ngrams", "untrained"): return get(TC, t, reader, "balanced")
    if reader == "llm": return llm_read(t)
    if reader == "out_best": return max([x for x in (get(TR, "read", t, "logits", "balanced"), get(TR, "read", t, "logits_network", "balanced")) if x is not None], default=None)
    return get(TR, "read", t, reader, "balanced")
def ch(reader, q):
    if reader == "out_best": return max([x for x in (get(MC, r, q, "balanced") for r in ("outputs", "outputs_network", "value_head")) if x is not None], default=None)
    if reader == "hid_best": return max([x for x in (get(MC, r, q, "balanced") for r in ("a", "taps", "hidden")) if x is not None], default=None)
    return get(MC, reader, q, "balanced")
def c4(reader, q): return get(CC, reader, q)
for t in TASKS:
    T = t.title()
    for tag, r in (("Label", "label"), ("OutLin", "logits"), ("OutNet", "logits_network"), ("OutBest", "out_best"), ("Last", "a"), ("Kernel", "a_kernel"), ("All", "all"), ("Input", "input_ngrams"), ("Untr", "untrained"), ("Llm", "llm")):
        M[f"vrT{tag}{T}"] = pcs(tw(r, t))
    M[f"vrTN{T}"] = P if TR is None else f"{TR['read'][t]['n_test']:,}".replace(",", "{,}")
M["vrTSentAcc"] = pcs(get(TR, "sentiment_check"))
for q in ("value", "engine", "weaker", "material", "mate1"):
    Q = {"mate1": "MateOne"}.get(q, q.title())
    for tag, r in (("Move", "move"), ("OutLin", "outputs"), ("OutNet", "outputs_network"), ("ValueHead", "value_head"), ("OutBest", "out_best"), ("Input", "input_network"), ("Untr", "untrained"), ("Last", "a"), ("Taps", "taps"),
                   ("Hidden", "hid_best"), ("HidNet", "hidden_network")):
        M[f"vrM{tag}{Q}"] = pcs(ch(r, q))
for q in ("value", "tactic"):
    Q = q.title()
    for tag, r in (("Last", "trained_last_hidden"), ("Taps", "trained_all_taps"), ("Untr", "untrained_all_taps"), ("UntrLast", "untrained_last_hidden"), ("Input", "board_network"), ("InputLin", "board_linear")):
        M[f"vrC{tag}{Q}"] = pcs(c4(r, q))
if CC:
    M["vrCGainValue"] = f"{100 * (CC['trained_all_taps']['value'] - CC['board_network']['value']):.0f}"
    BCV = js("c4_board_conv.json")
    if BCV:
        M["vrCConvValue"] = pcs(BCV["test_mean"]); M["vrCConvRange"] = f"{100 * BCV['test_min']:.1f} to {100 * BCV['test_max']:.1f}"; M["vrCGainOverConv"] = f"{100 * (CC['trained_all_taps']['value'] - BCV['test_mean']):.1f}"
    M["vrCNaiveGainValue"] = f"{100 * CC['trained_all_taps']['value'] - 69.8:.0f}"

def cell(x, best=None): return "--" if x is None else (f"\\textbf{{{100 * x:.1f}}}" if best is not None and abs(x - best) < 5e-4 else f"{100 * x:.1f}")
OLD = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", open(os.path.join(GEN, "numbers.tex")).read()))
old = lambda name: OLD[name].replace("\\%", "")              # numbers that make_tables.py computed
rowsR = [  # label, C4 value, C4 tactic (strings or floats), chess reader, tweet reader
    ("chance (most frequent answer$^\\ast$)", old("majValue"), old("majTactic"), "chance", "chance"),
    ("the decision (move / label)", old("cxMoveValue") + "$^\\dagger$", old("cxMoveTactic") + "$^\\dagger$", "move", "label"),
    ("all outputs, linear reader", old("probeLogitValue"), old("probeLogitTactic"), "outputs", "logits"),
    ("all outputs, best reader", old("nlLogitLegalValue"), old("nlLogitLegalTactic"), "out_best", "out_best"),
    ("\\emph{control:} the input, same labels", (lambda b: None if b is None else b["test_mean"])(js("c4_board_conv.json")) or c4("board_network", "value"), c4("board_network", "tactic"), "input_network", "input_ngrams"),
    ("\\emph{control:} untrained network, hidden", c4("untrained_all_taps", "value"), c4("untrained_all_taps", "tactic"), "untrained", "untrained"),
    ("last hidden layer $a$, linear", c4("trained_last_hidden", "value"), c4("trained_last_hidden", "tactic"), "a", "a"),
    ("all tapped hidden layers, linear", c4("trained_all_taps", "value"), c4("trained_all_taps", "tactic"), "hid_best", "all"),
    ("hidden layers, network reader", old("nlHidValue") + "$^\\ddagger$", old("nlHidTactic") + "$^\\ddagger$", "hidden_network", None)]
classes = {"value": 3, "engine": 2, "weaker": 2, "emotion": 4, "irony": 2, "offensive": 2}
L = ["\\begin{tabular}{l rr rrr rrr}", "\\toprule",
     " & \\multicolumn{2}{c}{Connect Four (5 logits)} & \\multicolumn{3}{c}{Maia-1900 (1{,}858 logits + value head)} & \\multicolumn{3}{c}{tweet classifier (3 logits)}\\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}",
     "the reader is given & value & tactic & value & engine & weaker & emotion & irony & offensive\\\\", "\\midrule"]
for lab, cv, ct, cr, tr_ in rowsR:
    cells = [lab]
    for x in (cv, ct): cells.append("--" if x is None else x.replace("\\%", "") if isinstance(x, str) else f"{100 * x:.1f}")
    for q in CQ: cells.append("--" if cr is None else f"{100 / classes[q]:.1f}" if cr == "chance" else cell(ch(cr, q)))
    for t in TASKS: cells.append("--" if tr_ is None else f"{100 / classes[t]:.1f}" if tr_ == "chance" else cell(tw(tr_, t)))
    L.append(" & ".join(cells) + "\\\\")
    if lab.startswith("all outputs, best") or lab.startswith("\\emph{control:} language"): L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]
write("table_readers.tex", L)

names_full = [("move", "the move it plays"), ("outputs", "all outputs, linear"), ("outputs_network", "all outputs, network"), ("value_head", "value head only (3 logits)"), ("input_network", "the position, network (no expert)"),
              ("untrained", "untrained network, hidden, linear"), ("a", "last hidden layer $a$, linear"), ("taps", "three pooled blocks, linear"), ("hidden", "$a$ and pooled blocks, linear"), ("hidden_network", "$a$ and pooled blocks, network")]
L = ["\\begin{tabular}{lrrrrrr}", "\\toprule", "the reader is given & inputs & value & engine & weaker & material & mate in one\\\\", "\\midrule",
     "chance & & 33.3 & 50.0 & 50.0 & 33.3 & 50.0\\\\"]
for r, lab in names_full:
    dims = get(MC, r, "value", "dims"); L.append(f"{lab} & {'--' if dims is None else f'{dims:,}'.replace(',', '{,}')} & " + " & ".join(cell(get(MC, r, q, "balanced")) for q in ("value", "engine", "weaker", "material", "mate1")) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]; write("table_chess_read_full.tex", L)
L = ["\\begin{tabular}{lrrr}", "\\toprule", "the reader is given & emotion & irony & offensive\\\\", "\\midrule", "chance & 25.0 & 50.0 & 50.0\\\\"]
for r, lab in (("label", "the label it assigns"), ("logits", "three logits, linear"), ("logits_network", "three logits, network"), ("input_ngrams", "the text: word and character $n$-grams (no expert)"), ("llm", "the text: 3B language model, zero-shot (no expert)"),
               ("untrained", "untrained network, hidden, linear"), ("a", "last hidden layer $a$, linear"), ("a_kernel", "kernel component of $a$, linear"), ("mid6", "encoder layer 6, mean over tokens, linear"), ("mid9", "encoder layer 9, mean over tokens, linear"),
               ("all", "$a$ and both encoder layers, linear")):
    L.append(lab + " & " + " & ".join(cell(tw(r, t)) for t in TASKS) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]; write("table_tweets_read_full.tex", L)

IM = js("image_read.json"); ITASK = ("imagenette", "pets", "dtd")
L = ["\\begin{tabular}{lrrr}", "\\toprule", "the reader is given & object (10) & breed (37) & texture (47)\\\\", "\\midrule", "chance & 10.0 & 2.7 & 2.1\\\\"]
for r_, lab in (("label", "the label it assigns"), ("logits", "both logits, linear reader"), ("logits_network", "both logits, network reader"), (None, None),
                ("input_cnn", "\\emph{control:} the pixels, convolutional network, same labels"), ("untrained", "\\emph{control:} untrained network, hidden"),
                ("backbone_before_fine_tuning", "\\emph{reference:} the public encoder it was fine-tuned from"), (None, None),
                ("a", "last hidden layer $a$, linear"), ("a_kernel", "kernel component of $a$, linear"), ("mid9", "encoder layer 9, mean over patches, linear")):
    L.append("\\midrule" if r_ is None else lab + " & " + " & ".join(cell(get(IM, t, r_)) for t in ITASK) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]; write("table_image_read.tex", L)
for t, T in zip(ITASK, ("Object", "Breed", "Texture")):
    for tag, r_ in (("Label", "label"), ("Out", "logits"), ("Last", "a"), ("Kernel", "a_kernel"), ("Mid", "mid9"), ("Untr", "untrained"), ("Input", "input_cnn"), ("Backbone", "backbone_before_fine_tuning")):
        M[f"vrI{tag}{T}"] = pcs(get(IM, t, r_))
    M[f"vrIN{T}"] = P if IM is None else f"{IM[t]['n_test']}"
CF = js("confound.json"); BCV2 = js("c4_board_conv.json")
if CF and IM:
    f1 = lambda v: "--" if v is None else f"{100 * v:.1f}"; sc_, wd = CF["scratch"], CF["wide"]
    rows = [("image-moderation ViT, object (10)", "2", "yes", get(IM, "imagenette", "logits"), get(IM, "imagenette", "a"), get(IM, "imagenette", "input_cnn")),
            ("tweet classifier, emotion (4)", "3", "yes", get(TR, "read", "emotion", "logits", "balanced"), get(TR, "read", "emotion", "a", "balanced"), get(TC, "emotion", "input_ngrams", "balanced")),
            ("ImageNet-1k ViT, breed (37)", "1{,}000", "yes", wd["pets"]["logits"], wd["pets"]["a"], get(IM, "pets", "input_cnn")),
            ("ImageNet-1k ViT, texture (47)", "1{,}000", "yes", wd["dtd"]["logits"], wd["dtd"]["a"], get(IM, "dtd", "input_cnn")),
            ("small CNN trained here, object (10)", "2", "no", max(sc_["logits"], sc_["logits_network"]), sc_["a"], sc_["input_same_architecture"]),
            ("Connect Four policy, value (3)", "5", "no", None, None, None), ("Maia-1900, value (3)", "1{,}858 + 3", "no", None, None, None)]
    L = ["\\begin{tabular}{lllrrr}", "\\toprule", "expert and question (classes) & logits & pretrained & outputs & hidden & input reader\\\\", "\\midrule"]
    for lab, k, pre, o, h, i_ in rows:
        if o is None: continue
        L.append(f"{lab} & {k} & {pre} & {f1(o)} & {f1(h)} & {f1(i_)}\\\\")
    L.append(f"Connect Four policy, value (3) & 5 & no & 69.8 & {f1(CC['trained_all_taps']['value'])} & {f1(BCV2['test_mean'] if BCV2 else CC['board_network']['value'])}\\\\")
    L.append(f"Maia-1900, value (3) & 1{{,}}858 + 3 & no & {f1(MC['value_head']['value']['balanced'])} & {f1(MC['taps']['value']['balanced'])} & {f1(MC['input_network']['value']['balanced'])}\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]; write("table_confound.tex", L)
    M.update(vrXScratchOut=pcs(max(sc_["logits"], sc_["logits_network"])), vrXScratchHidden=pcs(sc_["a"]), vrXScratchUntr=pcs(sc_["untrained"]), vrXScratchInput=pcs(sc_["input_same_architecture"]), vrXScratchAcc=pcs(sc_["expert_two_way_accuracy"]),
             vrXWideBreedOut=pcs(wd["pets"]["logits"]), vrXWideBreedHidden=pcs(wd["pets"]["a"]), vrXWideTextureOut=pcs(wd["dtd"]["logits"]), vrXWideTextureHidden=pcs(wd["dtd"]["a"]), vrXWideObjectOut=pcs(wd["imagenette"]["logits"]), vrXWideObjectHidden=pcs(wd["imagenette"]["a"]))
LS = js("tweets_llm_state.json")
if LS:
    for short, tag in (("Qwen2.5-0.5B-Instruct", "Half"), ("Qwen2.5-1.5B-Instruct", "OneHalf")):
        for t in ("emotion", "irony", "offensive"):
            e = get(LS, short, t)
            if e: M[f"vrTLm{tag}{t.title()}"] = pcs(e["llm_state"]); M[f"vrTLmExpert{t.title()}"] = pcs(e["expert_hidden_same_fit"]); M[f"vrTLm{tag}Diff{t.title()}"] = f"{100 * e['llm_minus_expert']:+.1f} {ci(e['llm_minus_expert_ci'])}"
SO = js("chess_style_output_families.json")
if SO:
    for k in ("aggressive", "quiet"):
        for fam, tag in (("offset", "Offset"), ("scale_offset", "ScaleOffset"), ("hidden_gain_offset", "Hidden")):
            e = get(SO, k, fam)
            if e: M[f"vwStyle{k.title()}{tag}"] = pcs(e["obtained"])
        if get(SO, k, "hidden_gain_offset") and get(SO, k, "scale_offset"): M[f"vwStyleGap{k.title()}"] = f"{100 * (SO[k]['hidden_gain_offset']['obtained'] - SO[k]['scale_offset']['obtained']):.0f}"
    if "vwStyleGapAggressive" in M and "vwStyleGapQuiet" in M:
        lo, hi = sorted([int(M["vwStyleGapAggressive"]), int(M["vwStyleGapQuiet"])]); M["vwStyleGap"] = f"{lo} to {hi}" if lo != hi else str(lo)
RV = js("route_wordcount_variants.json")
if RV:
    v = [x["instructions"] for x in RV["variants"].values()]; best = max(RV["variants"], key=lambda q: RV["variants"][q]["instructions"]); pb = RV["paired_vs_3B"][best]
    M.update(vbVarLow=pcs(min(v)), vbVarHigh=pcs(max(v)), vbVarDiff=f"{pb['difference_points']:.1f}", vbVarP=f"{pb['p']:.2f}", vbVarRefit=pcs(RV["state"]["Qwen2.5-3B-Instruct"]["instructions"]))
IC = js("image_compose.json")
if IC and get(IC, "objects", "given_true_class"):
    g = IC["objects"]["given_true_class"]; M.update(vcNoShare=f"{100 * (1 - g['says_yes']):.0f}\\%", vcCellAcc=f"{100 * g['accuracy']:.0f}\\%", vcAuc=f"{g['auc_of_margin']:.2f}", vcTrueObj=f"{100 * IC['objects']['true']['balanced']:.0f}\\%",
        vcHiddenObj=f"{100 * IC['objects']['hidden']['balanced']:.0f}\\%", vcDirectObj=f"{100 * IC['objects']['direct_probe_of_a_per_question']['balanced']:.0f}\\%", vcTruePet=f"{100 * IC['pets_species']['true']['balanced']:.0f}\\%",
        vcHiddenPet=f"{100 * IC['pets_species']['hidden']['balanced']:.0f}\\%", vcDirectPet=f"{100 * IC['pets_species']['direct_probe_of_a_per_question']['balanced']:.0f}\\%")
EV = js("c4_even_outputs_network.json")
if EV:
    v = [x["test_contested"] for x in EV["even"]["network_on_logits_and_legal"]]; M["vwEvenLogitNet"] = f"{100 * min(v):.1f}\\% and {100 * max(v):.1f}\\%"
# ------------------------------------------------------------------ writing: strength
ST, SD, CI = js("chess_steer.json"), js("chess_steer_deep.json"), js("chess_steer_ci.json")
fams = [("temperature", "one temperature on the outputs", "outputs", "convex"), ("output", "scale and offset on the outputs", "outputs", "convex"), ("gain_offset", "gain and offset on $a$", "last layer", "convex"), ("last_layer", "additive change of the final convolution", "last layer", "convex"),
        ("film", "gain and offset per channel after each block", "tower", "Adam"), ("lowrank8", "rank-8 channel mixing after each block", "tower", "Adam"), ("lowrank32", "rank-32 channel mixing after each block", "tower", "Adam"),
        ("finetune", "all weights of a copy", "everywhere", "Adam")]
def params(f):
    for S in (ST, SD):
        e = get(S, "pairs", "1900>1100", f"distil/{f}") or {}
        for k in ("params", "n_params"):
            if k in e: return e[k]
    return {"temperature": 1, "output": 3716, "gain_offset": 8192, "last_layer": 46160, "film": 896, "lowrank8": 6144, "lowrank32": 24576}.get(f)
L = ["\\begin{tabular}{llrlrr}", "\\toprule", "write & where & numbers & fitted by & move matching & log-likelihood\\\\", "\\midrule"]
for f, lab, where, how in fams:
    g = get(CI, "gap", f); p = params(f); e = get(SD, "pairs", "1900>1100", f"distil/{f}")
    if g is None and e is not None: g = dict(match=e["gap_closed_match"], loglik=e["gap_closed_loglik"])
    c = lambda k: P if g is None else f"{100 * g[k]:.0f}\\%" + (f" {ci(g[k + '_ci'])}" if k + "_ci" in g else "")
    L.append(f"{lab} & {where} & {'--' if p is None else f'{p:,}'.replace(',', '{,}')} & {how} & {c('match')} & {c('loglik')}\\\\")
    if f == "last_layer": L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]; write("table_strength.tex", L)
tagf = {"output": "Output", "gain_offset": "Gain", "last_layer": "Last", "film": "Film", "lowrank8": "LowrankEight", "lowrank32": "LowrankThreeTwo", "finetune": "Finetune"}
for f, tg in tagf.items():
    g = get(CI, "gap", f); e = get(SD, "pairs", "1900>1100", f"distil/{f}")
    if g is None and e is not None: g = dict(match=e["gap_closed_match"], loglik=e["gap_closed_loglik"])
    M[f"vw{tg}Loglik"] = P if g is None else f"{100 * g['loglik']:.0f}\\%"; M[f"vw{tg}LoglikCI"] = "" if g is None or "loglik_ci" not in g else ci(g["loglik_ci"])
    M[f"vw{tg}Match"] = P if g is None else f"{100 * g['match']:.0f}\\%"; M[f"vw{tg}MatchCI"] = "" if g is None or "match_ci" not in g else ci(g["match_ci"])
fit = get(ST, "pairs", "1900>1100", "distil/last_layer", "fit")
M["vwLastGrad"] = P if fit is None else sci(fit["grad_norm"])
M["vwNFit"] = P if ST is None else f"{ST['n']['train_all']:,}".replace(",", "{,}")
M["vwNTest"] = P if CI is None else f"{CI['n_positions']:,}".replace(",", "{,}"); M["vwNGames"] = P if CI is None else f"{CI['n_games']:,}".replace(",", "{,}")
w = get(CI, "whole_gap_match_points"); M["vwGapPoints"] = P if w is None else f"{w['value']:.1f}"; M["vwGapPointsCI"] = P if w is None else f"[{w['ci'][0]:.1f},\\,{w['ci'][1]:.1f}]"
d = get(CI, "gap", "lowrank8", "minus_last_layer"); M["vwEightMinusLast"] = P if d is None else f"{d['match_points']:.1f}"; M["vwEightMinusLastCI"] = P if d is None else f"[{d['match_ci'][0]:.1f},\\,{d['match_ci'][1]:.1f}]"

# solver state of the convex fits
SY = js("chess_styles.json"); L = ["\\begin{tabular}{llrrrl}", "\\toprule", "fit & family & numbers & iterations & gradient norm & stopped by\\\\", "\\midrule"]
def srow(what, fam, n, info):
    if info is None: return
    it = info.get("iterations"); gn = info.get("grad_norm"); conv = info.get("converged")
    L.append(f"{what} & {fam} & {n} & {'--' if it is None else it} & {'--' if gn is None else sci(gn)} & {'--' if conv is None else 'tolerance' if conv else BOLDLIM}\\\\")
for f, lab, where, how in fams[1:4]:
    e = get(ST, "pairs", "1900>1100", f"distil/{f}")
    if e and "fit" in e: srow("strength, toward Maia-1100", lab, f"{params(f):,}".replace(",", "{,}"), dict(e["fit"], converged=e["fit"].get("converged", e["fit"].get("iterations", 0) < 300)))
for k in ("aggressive", "quiet"):
    for r, lab, n in (("write", "gain and offset on $a$", "8{,}192"), ("write_gain_only", "gain on $a$", "4{,}096"), ("output_offset", "offset on the outputs", "1{,}858")):
        srow(f"style, {k}", lab, n, get(SY, k, r) if get(SY, k, r, "iterations") is not None else None)
GWS = js("gated_writes.json")
for k in ("moderate", "sarcasm"):
    srow(f"tweets, {k}", "gain and offset on $a$, gated by a probe of $a$", "3{,}072", get(GWS, "tweets", k, "gated_by_probe_of_a"))
    srow(f"tweets, {k}", "the same, gated by a probe of the outputs", "3{,}072", get(GWS, "tweets", k, "gated_by_probe_of_outputs"))
for r, lab, n in (("fixed_write", "gain and offset on $a$", "512"), ("gated_by_value_probe_of_a", "the same, gated by a probe of $a$", "1{,}536"), ("gated_by_value_probe_of_outputs", "the same, gated by a probe of the outputs", "1{,}536"), ("gated_by_true_value", "the same, gated by the true value", "1{,}536")):
    srow("solved game, even", lab, n, get(GWS, "c4", "even", r))
L += ["\\bottomrule", "\\end{tabular}"]; write("table_solver.tex", L)

# ------------------------------------------------------------------ writing: tweets
GW = js("gated_writes.json")
if TR and GW:
    for k in ("moderate", "sarcasm"):
        for r_ in ("gated_by_probe_of_a", "gated_by_probe_of_outputs", "rehead_soft_gate_by_probe_of_a", "rehead_hard_gate_by_probe_of_a"):
            if get(GW, "tweets", k, r_): TR["write"][k][r_] = GW["tweets"][k][r_]
TRV = js("tweets_trivial_rules.json")
if TR and TRV:
    for k in ("moderate", "sarcasm"): TR["write"][k]["always_apply"] = TRV[k]["always_apply"]
rowsW = [("unsteered", "\\emph{trivial:} classifier unchanged"), ("always_apply", "\\emph{trivial:} the change applied to every tweet"), ("output_offset", "offset on the outputs"), ("output_affine", "affine map of the outputs"), ("output_network", "network on the outputs"),
         ("output_probe_then_rule", "probe of the outputs, then the rule"), ("hidden_gain_offset", "gain and offset on $a$ (convex write)"), ("gated_by_probe_of_outputs", "the same, gated by a probe of the outputs"), ("gated_by_probe_of_a", "the same, gated by a probe of $a$ (convex)"),
         ("probe_then_rule", "probe of $a$, then the rule"), ("rule_with_true_labels", "\\emph{rule with the true property}")]
L = ["\\begin{tabular}{l rrrr rrrr}", "\\toprule", " & \\multicolumn{4}{c}{moderate} & \\multicolumn{4}{c}{sarcasm}\\\\", "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
     " & changed & kept & mean & right & changed & kept & mean & right\\\\", "\\midrule"]
for r, lab in rowsW:
    cells = [lab]
    for k in ("moderate", "sarcasm"):
        e = get(TR, "write", k, r); cells += [P] * 4 if e is None else [f"{100 * e['changed_where_asked']:.1f}", f"{100 * e['kept_where_not_asked']:.1f}", f"{100 * e['balanced']:.1f}", f"{100 * e['right']:.1f}"]
    L.append(" & ".join(cells) + "\\\\")
    if r in ("always_apply", "output_probe_then_rule", "probe_then_rule"): L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]; write("table_tweets_write.tex", L)
for k in ("moderate", "sarcasm"):
    K = k.title()
    for tag, r in (("Gated", "gated_by_probe_of_a"), ("GatedOut", "gated_by_probe_of_outputs"), ("GatedLow", "rehead_soft_gate_by_probe_of_a"), ("Write", "hidden_gain_offset"), ("Affine", "output_affine"), ("Net", "output_network"), ("Pipe", "probe_then_rule"), ("OutPipe", "output_probe_then_rule"), ("Offset", "output_offset")):
        M[f"vw{K}{tag}"] = pcs(get(TR, "write", k, r, "balanced")); M[f"vw{K}{tag}Right"] = pcs(get(TR, "write", k, r, "right"))
    if TRV:
        M[f"vw{K}AlwaysMean"] = pcs(TRV[k]["always_apply"]["balanced"]); M[f"vw{K}AlwaysRight"] = pcs(TRV[k]["always_apply"]["right"]); M[f"vw{K}NothingRight"] = pcs(TRV[k]["unchanged"]["right"])
        M[f"vw{K}AlwaysDraw"] = f"{100 * TRV[k]['always_apply']['expected_on_system_draw']:.0f}\\%"; M[f"vw{K}NChange"] = str(TRV[k]["n_change"]); M[f"vw{K}N"] = str(TRV[k]["n"])
    e = get(TR, "write", k, "unsteered", "right"); M[f"vw{K}Share"] = P if e is None else f"{100 * (1 - e):.0f}\\%"

for mode in ("even", "lose"):
    Md = mode.title()
    for tag, r_ in (("Fixed", "fixed_write"), ("Gated", "gated_by_value_probe_of_a"), ("GatedOut", "gated_by_value_probe_of_outputs"), ("GatedTrue", "gated_by_true_value"), ("GatedLow", "rehead_soft_gate_by_value_probe_of_a")):
        M[f"vwC{Md}{tag}"] = pcs(get(GW, "c4", mode, r_, "acc"))
# ------------------------------------------------------------------ routing
SC4, SCH, RP = js("scale_select_c4.json"), js("scale_select_chess.json"), js("route_paired.json")
def best_depth(e):
    d = e["depths"]; k = max(d, key=lambda x: d[x]["cv_accuracy"]); return d[k]
def rcells(e, opp=True):
    if e is None: return ["--"] * 3
    c = e.get("instr_correct_ci", e.get("instr_ci"))
    return [f"{100 * e['instr_correct']:.1f} {ci(c)}", f"{100 * e['instr_opposite']:.1f}" if opp else "--", f"{100 * e['unrelated_closed']:.1f}"]
def tcells(e):
    if e is None: return ["--"] * 2
    return [f"{100 * e['instr_correct']:.1f} {ci(e.get('instr_correct_ci', e.get('instr_ci')))}", f"{100 * e['unrelated_closed']:.1f}"]
TS = js("tweets_system_Qwen2.5-3B-Instruct.json"); TSC = js("scale_select_tweets.json")
L = ["\\begin{tabular}{l rrr rrr rr}", "\\toprule", " & \\multicolumn{3}{c}{Connect Four} & \\multicolumn{3}{c}{chess} & \\multicolumn{2}{c}{tweets}\\\\", "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}",
     "router & right & opp. & closed & right & opp. & closed & right & closed\\\\", "\\midrule"]
tf_ch = get(LB, "tfidf", "chess") or get(SCH, "tfidf")
L.append(" & ".join(["word counts (TF-IDF)"] + rcells(get(SC4, "tfidf")) + rcells(tf_ch) + tcells(get(LB, "tfidf", "tweets"))) + "\\\\")
for enc, lab in (("all-MiniLM-L6-v2", "sentence encoder, MiniLM (22M)"), ("bge-base-en-v1.5", "sentence encoder, BGE-base (109M)")):
    L.append(" & ".join([lab] + ["--"] * 3 + rcells(get(LB, "embed", enc, "chess")) + tcells(get(LB, "embed", enc, "tweets"))) + "\\\\")
for v, lab in (("descriptions", "3B model chooses from a menu"), ("descriptions_and_examples", "\\quad with one example per option")):
    L.append(" & ".join([lab] + ["--"] * 3 + rcells(get(LB, "menu", "Qwen2.5-3B-Instruct", "chess", v)) + tcells(get(LB, "menu", "Qwen2.5-3B-Instruct", "tweets", v))) + "\\\\")
L.append("\\midrule"); L.append("\\multicolumn{9}{l}{\\emph{logistic regression on the residual state of a frozen language model}}\\\\")
for short, lab in (("SmolLM2-135M-Instruct", "SmolLM2, 135M"), ("SmolLM2-360M-Instruct", "SmolLM2, 360M"), ("Qwen2.5-0.5B-Instruct", "Qwen2.5, 0.5B"), ("Qwen2.5-1.5B-Instruct", "Qwen2.5, 1.5B"), ("Qwen2.5-3B-Instruct", "Qwen2.5, 3B"), ("Qwen2.5-7B-Instruct", "Qwen2.5, 7B")):
    e4 = best_depth(SC4[short]) if get(SC4, short) else None; ec = best_depth(SCH[short]) if get(SCH, short) else None
    et = best_depth(TSC[short]) if get(TSC, short) else (dict(instr_correct=TS["instructions"]["right_write"], instr_correct_ci=TS["instructions"]["right_write_ci"], unrelated_closed=TS["unrelated"]["closed"]) if short == "Qwen2.5-3B-Instruct" and TS and "unrelated" in TS else None)
    L.append(" & ".join(["\\quad " + lab] + rcells(e4) + rcells(ec) + tcells(et)) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]; write("table_route.tex", L)
M["vbBgeChess"] = pcs(get(LB, "embed", "bge-base-en-v1.5", "chess", "instr_correct")); M["vbMiniChess"] = pcs(get(LB, "embed", "all-MiniLM-L6-v2", "chess", "instr_correct"))
M["vbTfidfChess"] = pcs(get(tf_ch, "instr_correct")); M["vbTfidfTweets"] = pcs(get(LB, "tfidf", "tweets", "instr_correct")); M["vbBgeTweets"] = pcs(get(LB, "embed", "bge-base-en-v1.5", "tweets", "instr_correct"))
mn = lambda task, v, k: get(LB, "menu", "Qwen2.5-3B-Instruct", task, v, k)
M["vbMenuChess"] = pcs(mn("chess", "descriptions", "instr_correct")); M["vbMenuExChess"] = pcs(mn("chess", "descriptions_and_examples", "instr_correct")); M["vbMenuChessClosed"] = pcs(mn("chess", "descriptions", "unrelated_closed"))
M["vbMenuTweets"] = pcs(mn("tweets", "descriptions", "instr_correct")); M["vbMenuExTweets"] = pcs(mn("tweets", "descriptions_and_examples", "instr_correct"))
for a, A in (("Qwen2.5-3B-Instruct", "Three"), ("Qwen2.5-7B-Instruct", "Seven")):
    for b, B in (("tfidf", "Tfidf"), ("bge", "Bge")):
        e = get(RP, "paired", f"{a} - {b}")
        M[f"vbPaired{A}{B}"] = P if e is None else f"{e['points']:.1f}"; M[f"vbPaired{A}{B}CI"] = P if e is None else f"[{e['ci'][0]:.0f},\\,{e['ci'][1]:.0f}]"; M[f"vbPaired{A}{B}P"] = P if e is None else (f"{e['mcnemar_p']:.3f}" if e["mcnemar_p"] >= 0.001 else "<0.001")
M["vbRefitThree"] = pcs(get(RP, "accuracy", "Qwen2.5-3B-Instruct"))

# ------------------------------------------------------------------ assembled systems
CS = js("chess_system_Qwen2.5-3B-Instruct.json"); FE = None
p = os.path.join(ROOT, "results", "full_eval.jsonl")
if os.path.exists(p):
    for line in open(p):
        r = json.loads(line)
        if (r.get("name") or r.get("tag")) == "v3_s0": FE = r
for q in ("move", "value", "worst", "tactic"):
    e = get(FE, "questions_blind", "blind", q); M[f"vsBridge{q.title()}"] = pcs(get(e, "acc")); M[f"vsBridgeOpen{q.title()}"] = pcs(get(e, "acc_open"))
def find(d, key):
    if isinstance(d, dict):
        if key in d: return d[key]
        for v in d.values():
            x = find(v, key)
            if x is not None: return x
    return None
M["vsPortMinutes"] = P if CS is None else f"{CS['fit_port_write_seconds'] / 60:.0f}"
print("chess system keys:", list(CS.keys()) if CS else None); print("tweets system keys:", list(TS.keys()) if TS else None)

def ntp(x): return x if isinstance(x, int) else sum(ntp(v) for v in x.values())
def sysrows(S, tweets=False):
    if S is None: return [P] * 9
    I = S.get("instructions"); U = S.get("unrelated"); idn = S.get("closed_gate_identical_replies", S.get("identical")); qa = S.get("questions_all"); pa = S.get("probe_accuracy_test"); lat = S.get("latency_seconds")
    fit = sum(S.get(k, 0) for k in ("fit_port_write_seconds", "fit_steering_seconds", "fit_answers_seconds"))
    qn = sum(v["n"] for v in S["questions"].values()) if "questions" in S else None; qc = qa["correct"] if isinstance(qa, dict) else qa
    return [P if I is None else f"{I['n']}", P if I is None else f"{100 * I['right_write']:.1f}\\% {ci(I['right_write_ci'])}", P if U is None else (f"all {U['n']}" if U['closed'] == 1 else f"{100 * U['closed']:.1f}\\% {ci(U['closed_ci'])} of {U['n']}"),
            P if idn is None or idn.get("identical") is None else f"{round(idn['identical'] * idn['n'])} of {idn['n']}", P if qc is None else f"{100 * qc:.1f}\\% of {qn}",
            P if not pa else f"{100 * sum(pa.values()) / len(pa):.1f}\\%", f"{ntp(S['n_train_prompts']):,}".replace(",", "{,}"), f"{fit / 60:.0f} min",
            "--" if lat is None else f"{lat['grafted_12_tokens_median']:.2f}\\,s / {lat['base_12_tokens_median']:.2f}\\,s"]
labs = ["instructions (unseen)", "\\quad read as the behaviour asked for", "unrelated prompts left to the base model", "\\quad identical replies (checked)", "questions answered correctly (generated)", "\\quad probes alone, question given (balanced)",
        "training prompts", "time to fit, four CPU cores", "12-token reply, grafted / base"]
a_, b_ = sysrows(CS), sysrows(TS, True)
L = ["\\begin{tabular}{lll}", "\\toprule", " & chess (Maia-1900) & tweets (sentiment classifier)\\\\", "\\midrule"] + [f"{l} & {x} & {y}\\\\" for l, x, y in zip(labs, a_, b_)] + ["\\bottomrule", "\\end{tabular}"]
write("table_systems.tex", L)
if TS:
    I = TS.get("instructions", {}); U = TS.get("unrelated", {})
    M["vsTRight"] = pcs(I.get("right_write")); M["vsTRightCI"] = ci(I.get("right_write_ci")); M["vsTClosed"] = "all" if U.get("closed") == 1 else pcs(U.get("closed")); M["vsTQAll"] = pcs(TS.get("questions_all"))
    for q, v in TS.get("questions", {}).items(): M[f"vsTQ{q.title()}"] = f"{100 * v['correct']:.0f}\\%"
    M["vsTN"] = P if not I else f"{I['n']}"; M["vsTUnN"] = P if not U else f"{U['n']}"; idn = TS.get("identical")
    M["vsTIdent"] = P if not idn or idn.get("identical") is None else f"{round(idn['identical'] * idn['n'])} of {idn['n']}"
    for m, v in TS.get("writes", {}).items():
        for r_, e in v.items():
            if r_ in ("moderate", "sarcasm", "none"): M[f"vsTW{m.title()}{r_.title()}"] = pcs((e["changed_where_asked"] + e["kept_where_not_asked"]) / 2)
    M["vsTFit"] = f"{(TS.get('fit_steering_seconds', 0) + TS.get('fit_answers_seconds', 0)) / 60:.0f}"
    for m, v in I.get("label_as_asked", {}).items(): M[f"vsTAsked{m.title()}"] = pcs(v)
    for m, v in I.get("by_behaviour", {}).items(): M[f"vsTRight{m.title()}"] = f"{100 * v:.0f}\\%"

TG = js("tweets_system_gated.json")
if TG:
    for k in ("fixed", "gated"):
        for m in ("moderate", "sarcasm"): M[f"vsTG{k.title()}{m.title()}"] = f"{100 * TG['label_as_asked'][k][m]:.0f}\\% {ci(TG['label_as_asked_ci'][k][m])}"
    for m in ("moderate", "sarcasm"): M[f"vsTGDiff{m.title()}"] = f"{100 * TG['paired_gated_minus_fixed'][m]['diff']:.0f} points {ci(TG['paired_gated_minus_fixed'][m]['ci'])}"

if get(CI, "gap", "temperature"):
    M["vwTempLL"] = f"{100 * CI['gap']['temperature']['loglik']:.0f}\\% {ci(CI['gap']['temperature']['loglik_ci'])}"; M["vwTempScale"] = f"{CI['temperature_scale']:.2f}"
    for f_, tag in (("output", "Out"), ("gain_offset", "Gain"), ("last_layer", "Last"), ("film", "Film"), ("lowrank32", "LowThirtyTwo")):
        M[f"vwOverTemp{tag}"] = f"{100 * (CI['gap'][f_]['loglik'] - CI['gap']['temperature']['loglik']):.0f}"

# everything the text asks for that is still missing
_pend = set()
for _f in glob.glob(os.path.join(HERE, "sections", "*.tex")) + [os.path.join(HERE, "main.tex")]:
    if os.path.basename(_f).startswith("old_"): continue
    for _m in re.findall(r"\\((?:vr|vw|vb|vs)[A-Z][A-Za-z]*)", open(_f).read()): _pend.add(_m)
HAND = os.path.join(HERE, "v2_hand.json"); hand = json.load(open(HAND)) if os.path.exists(HAND) else {}
M.update(hand)
_missing = sorted(k for k in _pend if k not in M)
for k in _missing: M[k] = P
print("PENDING:", _missing); print("pending values:", sorted(k for k, v in M.items() if v == P and k in _pend))
open(os.path.join(GEN, "v2_numbers.tex"), "w").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")
print("macros:", len(M))
