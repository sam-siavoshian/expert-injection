"""Tables and macros for the public-network experiments (chess, larger language models).
Reads results/*.json, writes generated/chess_numbers.tex and generated/table_chess_*.tex.  No hand-typed numbers."""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results"); GEN = os.path.join(HERE, "generated")
M = {}
def js(name):
    p = os.path.join(RES, name); return json.load(open(p)) if os.path.exists(p) else None
pct = lambda x, d=1: "--" if x is None else f"{100 * x:.{d}f}"
ci = lambda v: f"[{100 * v[0]:.0f},\\,{100 * v[1]:.0f}]"
def write(name, lines): open(os.path.join(GEN, name), "w").write("\n".join(lines) + "\n")
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

# ------------------------------------------------------------------ reference
ref = js("chess_reference.json")
if ref:
    for r in (1100, 1500, 1900):
        for b in (1100, 1500, 1900):
            M[f"crMatch{WORDS[r // 400 - 2].title()}On{WORDS[b // 400 - 2].title()}"] = pct(ref["match"][f"maia-{r}"][str(b)]) + "\\%"
    M["crAgreeLowHigh"] = pct(ref["agreement"]["1100-1900"]) + "\\%"
    M["crNTest"] = f"{sum(ref['n_positions'].values()):,}"; M["crNGames"] = f"{sum(ref['n_games_total'].values()):,}"
    for b in (1100, 1500, 1900):
        M[f"crHumanCp{WORDS[b // 400 - 2].title()}"] = f"{ref['stockfish']['humans'][str(b)]:.0f}"; M[f"crNetCp{WORDS[b // 400 - 2].title()}"] = f"{ref['stockfish']['nets'][f'maia-{b}']:.0f}"
    M["crNStockfish"] = f"{ref['stockfish']['n']:,}"
    L = ["\\begin{tabular}{lrrrrrrr}", "\\toprule", " & \\multicolumn{7}{c}{rating band of the players (move-matching, \\%)}\\\\", "network & 900 & 1100 & 1300 & 1500 & 1700 & 1900 & 2100\\\\", "\\midrule"]
    for r in (1100, 1500, 1900):
        cells = [pct(ref["match_extra_bands"][f"maia-{r}"]["900"]), pct(ref["match"][f"maia-{r}"]["1100"]), pct(ref["match_extra_bands"][f"maia-{r}"]["1300"]), pct(ref["match"][f"maia-{r}"]["1500"]),
                 pct(ref["match_extra_bands"][f"maia-{r}"]["1700"]), pct(ref["match"][f"maia-{r}"]["1900"]), pct(ref["match_extra_bands"][f"maia-{r}"]["2100"])]
        L.append(f"Maia-{r} & " + " & ".join(cells) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]; write("table_chess_reference.tex", L)

# ------------------------------------------------------------------ reading
rd = js("chess_read.json")
if rd and "maia1900" in rd:
    m = rd["maia1900"]; QS = [("value", "who is better"), ("mate1", "mate in one"), ("capture", "capture avail."), ("check", "in check"), ("material", "material"), ("phase", "phase"), ("castle", "can castle"), ("check_available", "check avail.")]
    IFS = [("move", "the move it plays (a tool call)"), ("policy", "its policy on the legal moves"), ("raw_logits", "all 1858 raw logits"), ("a", "$a$: input of the final layer"),
           ("a_kernel", "\\quad kernel component of $a$"), ("taps", "three earlier blocks, pooled (192)"), ("a+taps", "$a$ and the pooled blocks")]
    L = ["\\begin{tabular}{l" + "r" * len(QS) + "}", "\\toprule", "what the reader is given & " + " & ".join(q for _, q in QS) + "\\\\", "\\midrule",
         "classes & " + " & ".join(str(rd["n_classes"][k]) for k, _ in QS) + "\\\\", "\\midrule"]
    for k, name in IFS:
        if k in m and all(q in m[k] for q, _ in QS):
            L.append(name + " & " + " & ".join(pct(m[k][q]["balanced"]) for q, _ in QS) + "\\\\")
            for q, _ in QS:
                M[f"rd{k.replace('_', '').replace('+', 'And').title()}{q.replace('_', '').title()}"] = pct(m[k][q]["balanced"]) + "\\%"
    L += ["\\bottomrule", "\\end{tabular}"]; write("table_chess_read.tex", L)
    M["rdRank"] = str(m["rank_W"]); M["rdKernelDim"] = f"{m['kernel_dim']:,}"; M["rdKernelEnergy"] = pct(m["kernel_energy_share"], 0) + "\\%"
    M["rdNTrain"] = f"{rd['n_train']:,}"; M["rdNTest"] = f"{rd['n_test']:,}"

# ------------------------------------------------------------------ styles
st = js("chess_styles.json")
if st:
    ROWS = [("unsteered", "unsteered"), ("output_offset", "offset on the outputs (1,858)"), ("write_gain_only", "hidden write, gain only (4,096)"), ("write", "hidden write, gain and offset (8,192)"), ("rule", "the rule itself")]
    L = ["\\begin{tabular}{lrrrrrrrr}", "\\toprule", " & \\multicolumn{4}{c}{\\emph{aggressive}} & \\multicolumn{4}{c}{\\emph{quiet}}\\\\", "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
         " & obtained & rule's move & kept & cp loss & obtained & rule's move & kept & cp loss\\\\", "\\midrule"]
    for k, name in ROWS:
        cells = []
        for b in ("aggressive", "quiet"):
            r = st[b][k]; cells += [pct(r["obtained"]), pct(r["same_as_rule"]), pct(r["unchanged_where_no_choice"]), f"{r['cp_loss']:.0f}"]
            M[f"st{b.title()}{k.replace('_', ' ').title().replace(' ', '')}"] = pct(r["obtained"]) + "\\%"
            M[f"st{b.title()}{k.replace('_', ' ').title().replace(' ', '')}Kept"] = pct(r["unchanged_where_no_choice"]) + "\\%"
        L.append(name + " & " + " & ".join(cells) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]; write("table_chess_styles.tex", L)
    M["stNChoiceAgg"] = f"{st['aggressive']['unsteered']['n_choice']:,}"; M["stNFit"] = f"{st['n_fit']:,}"; M["stNTest"] = f"{st['n_test']:,}"

# ------------------------------------------------------------------ skill
sk, dp = js("chess_steer.json"), js("chess_steer_deep.json")
if sk and "1900>1100" in sk["pairs"]:
    P = sk["pairs"]["1900>1100"]; D = (dp or {}).get("pairs", {}).get("1900>1100", {})
    def line(name, R, params, where):
        h = R["human"]; g = "--" if "gap_closed_match" not in R else f"{100 * R['gap_closed_match']:.0f}"; gl = "--" if "gap_closed_loglik" not in R else f"{100 * R['gap_closed_loglik']:.0f}"
        return f"{name} & {where} & {params} & {pct(h['1100']['match'])} & {h['1100']['loglik']:.3f} & {pct(h['1900']['match'])} & {pct(R['agree_with_net']['1100'])} & {g} & {gl}\\\\"
    L = ["\\begin{tabular}{llrrrrrrr}", "\\toprule", " & & & \\multicolumn{2}{c}{players rated 1100} & 1900 & agrees with & \\multicolumn{2}{c}{gap closed (\\%)}\\\\",
         "write & fitted by & numbers & match & log-lik. & match & Maia-1100 & match & log-lik.\\\\", "\\midrule", line("none (Maia-1900 as it is)", P["unsteered"], "0", "--"), "\\midrule"]
    NAMES = {"output": "scale and offset on the outputs", "gain_offset": "gain and offset on $a$", "last_layer": "additive change of the whole final layer"}
    for t, tn in (("distil", "distilled from Maia-1100"), ("human", "fitted to human moves")):
        L.append(f"\\multicolumn{{9}}{{l}}{{\\emph{{last layer, convex; {tn}}}}}\\\\")
        for fam in ("output", "gain_offset", "last_layer"):
            if f"{t}/{fam}" in P:
                R = P[f"{t}/{fam}"]; L.append(line("\\quad " + NAMES[fam], R, f"{R['n_params']:,}", "L-BFGS"))
                M[f"sk{t.title()}{fam.replace('_', ' ').title().replace(' ', '')}Gap"] = f"{100 * R['gap_closed_match']:.0f}\\%"; M[f"sk{t.title()}{fam.replace('_', ' ').title().replace(' ', '')}GapLL"] = f"{100 * R['gap_closed_loglik']:.0f}\\%"
                M[f"sk{t.title()}{fam.replace('_', ' ').title().replace(' ', '')}Agree"] = pct(R["agree_with_net"]["1100"]) + "\\%"
    DN = {"film": "gain and offset per channel after every block", "lowrank8": "rank-8 channel mixing after every block", "lowrank32": "rank-32 channel mixing after every block", "finetune": "\\emph{reference: every weight of a copy trained}"}
    rows = [(k, v) for k, v in D.items() if k.startswith("distil/")]
    if rows:
        L.append("\\multicolumn{9}{l}{\\emph{inside the tower, not convex; distilled from Maia-1100}}\\\\")
        for k, R in rows:
            fam = k.split("/")[1]; L.append(line("\\quad " + DN.get(fam, fam), R, f"{R['n_params']:,}", "Adam")); M[f"skDeep{fam.title()}Gap"] = f"{100 * R['gap_closed_match']:.0f}\\%"; M[f"skDeep{fam.title()}GapLL"] = f"{100 * R['gap_closed_loglik']:.0f}\\%"
            M[f"skDeep{fam.title()}Agree"] = pct(R["agree_with_net"]["1100"]) + "\\%"
    L += ["\\midrule", line("the public Maia-1100 network", P["native_target_net"], "--", "--"), "\\bottomrule", "\\end{tabular}"]; write("table_chess_skill.tex", L)
    M["skUnsteeredMatch"] = pct(P["unsteered"]["human"]["1100"]["match"]) + "\\%"; M["skNativeMatch"] = pct(P["native_target_net"]["human"]["1100"]["match"]) + "\\%"
    M["skUnsteeredAgree"] = pct(P["unsteered"]["agree_with_net"]["1100"]) + "\\%"

# ------------------------------------------------------------------ strength dial
dl = js("chess_dial.json")
if dl and ref and "lowrank8" in dl["dials"]:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    BANDS = ["900", "1100", "1300", "1500", "1700", "1900", "2100"]; xs = [int(b) for b in BANDS]
    pub = lambda r: [ref["match_extra_bands"][f"maia-{r}"][b] if b in ref["match_extra_bands"][f"maia-{r}"] else ref["match"][f"maia-{r}"][b] for b in BANDS]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.3)); D = dl["dials"]["lowrank8"]; cols = plt.cm.viridis
    for al in ("0.0", "0.5", "1.0", "1.5"):
        if al in D: ax[0].plot(xs, [100 * D[al]["match"][b] for b in BANDS], "-o", ms=3.5, lw=1.5, color=cols(float(al) / 1.8), label=f"write $\\times$ {al}")
    ax[0].plot(xs, [100 * v for v in pub(1100)], "--", color="#c0661a", lw=1.2, label="public Maia-1100"); ax[0].plot(xs, [100 * v for v in pub(1500)], ":", color="#888888", lw=1.2, label="public Maia-1500")
    ax[0].set_xlabel("rating band of the human players"); ax[0].set_ylabel("human move matched (%)"); ax[0].set_xticks(xs); ax[0].legend(fontsize=6.5, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.42)); ax[0].set_ylim(41, 54.5); ax[0].set_title("frozen Maia-1900, one rank-8 write, scaled", fontsize=9)
    for fam, nm, c in (("film", "gain and offset per channel (896)", "#1f6f8b"), ("lowrank8", "rank-8 mixing (6,144)", "#c0661a"), ("lowrank32", "rank-32 mixing (24,576)", "#5b6573")):
        if fam in dl["dials"]:
            als = sorted(float(a) for a in dl["dials"][fam]); ax[1].plot(als, [dl["dials"][fam][str(a)]["cp_loss"] for a in als], "-o", ms=3.5, lw=1.5, color=c, label=nm)
    for b, ls in (("1900", ":"), ("1500", "--"), ("1100", "-.")):
        ax[1].axhline(ref["stockfish"]["humans"][b], color="#999999", lw=0.9, ls=ls); ax[1].text(-0.48, ref["stockfish"]["humans"][b] + 0.8, f"humans rated {b}", fontsize=7, color="#666666")
    ax[1].set_xlabel("scale of the write"); ax[1].set_ylabel("centipawn loss per move"); ax[1].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.8)); ax[1].set_title("strength (Stockfish, depth 10)", fontsize=9)
    for a_ in ax: a_.spines[["top", "right"]].set_visible(False); a_.tick_params(labelsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figures", "chess_dial.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(HERE, "figures", "chess_dial.png"), bbox_inches="tight", dpi=160); plt.close(fig)
    L = ["\\begin{tabular}{lr" + "r" * len(BANDS) + "rr}", "\\toprule", " & & \\multicolumn{7}{c}{human move matched (\\%), by rating band} & best band & cp\\\\", "write & scale & " + " & ".join(BANDS) + " & (log-lik.) & loss\\\\", "\\midrule"]
    for fam, nm in (("film", "per-channel gain and offset"), ("lowrank8", "rank-8 mixing"), ("lowrank32", "rank-32 mixing")):
        if fam not in dl["dials"]: continue
        for al in ("-0.5", "0.0", "0.5", "1.0", "1.5", "2.0"):
            if al in dl["dials"][fam]:
                r = dl["dials"][fam][al]; best = max(r["match"].values())
                L.append(f"{nm if al == '-0.5' else ''} & {al} & " + " & ".join(("\\textbf{%s}" if r["match"][b] == best else "%s") % pct(r["match"][b]) for b in BANDS) + f" & {r['best_band_by_loglik']} & {r['cp_loss']:.0f}\\\\")
        L.append("\\midrule")
        for al in ("0.0", "0.5", "1.0", "1.5", "2.0"):
            if al in dl["dials"][fam]:
                tag = {"film": "Film", "lowrank8": "LowEight", "lowrank32": "LowThirtyTwo"}[fam] + {"0.0": "Zero", "0.5": "Half", "1.0": "One", "1.5": "OneHalf", "2.0": "Two"}[al]
                M["dl" + tag + "Cp"] = f"{dl['dials'][fam][al]['cp_loss']:.0f}"; M["dl" + tag + "Best"] = str(dl["dials"][fam][al]["best_band_by_loglik"])
    mix = dl["dials"].get("two networks, mixed logits", {})
    for al in ("0.0", "0.5", "1.0"):
        if al in mix:
            r = mix[al]; best = max(r["match"].values())
            L.append(f"{'mixed logits of Maia-1900 and Maia-1100' if al == '0.0' else ''} & {al} & " + " & ".join(("\\textbf{%s}" if r["match"][b] == best else "%s") % pct(r["match"][b]) for b in BANDS) + f" & {r['best_band_by_loglik']} & {r['cp_loss']:.0f}\\\\")
    if L[-1] == "\\midrule": L.pop()
    L += ["\\bottomrule", "\\end{tabular}"]; write("table_chess_dial.tex", L)

# ------------------------------------------------------------------ selector against language-model size
SIZES = [("SmolLM2-135M-Instruct", "SmolLM2, 135M"), ("SmolLM2-360M-Instruct", "SmolLM2, 360M"), ("Qwen2.5-0.5B-Instruct", "Qwen2.5, 0.5B"), ("Qwen2.5-1.5B-Instruct", "Qwen2.5, 1.5B"),
         ("Qwen2.5-3B-Instruct", "Qwen2.5, 3B"), ("Qwen2.5-7B-Instruct", "Qwen2.5, 7B")]
sc = {"c4": js("scale_select_c4.json"), "chess": js("scale_select_chess.json")}
if all(sc.values()):
    L = ["\\begin{tabular}{lrrrrrrrrrr}", "\\toprule", " & \\multicolumn{5}{c}{Connect Four prompts (3 behaviours)} & \\multicolumn{5}{c}{chess prompts (5 behaviours)}\\\\", "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
         "representation & depth & right & 95\\% & opp. & closed & depth & right & 95\\% & opp. & closed\\\\", "\\midrule"]
    def cells(r, depth="--"):
        return [depth, pct(r["instr_correct"]), ci(r["instr_correct_ci"]), pct(r["instr_opposite"]), pct(r["unrelated_closed"])]
    L.append("words (TF-IDF, 1--2-grams) & " + " & ".join(cells(sc["c4"]["tfidf"]) + cells(sc["chess"]["tfidf"])) + "\\\\"); L.append("\\midrule")
    M["scTfidfCfour"] = pct(sc["c4"]["tfidf"]["instr_correct"]) + "\\%"; M["scTfidfChess"] = pct(sc["chess"]["tfidf"]["instr_correct"]) + "\\%"
    for key, name in SIZES:
        row = []
        for task in ("c4", "chess"):
            if key in sc[task] and sc[task][key]["depths"]:
                d = sc[task][key]["depths"]; best = max(d, key=lambda f: d[f]["cv_accuracy"]); r = d[best]; row += cells(r, f"{r['layer']}/{sc[task][key]['n_layers']}")
                tag = key.split("-")[1].replace(".", "p").replace("M", "M").replace("B", "B"); tname = {"135M": "Tiny", "360M": "Small", "0p5B": "Half", "1p5B": "OneFive", "3B": "Three", "7B": "Seven"}[tag]
                M[f"sc{tname}{'Cfour' if task == 'c4' else 'Chess'}"] = pct(r["instr_correct"]) + "\\%"; M[f"sc{tname}{'Cfour' if task == 'c4' else 'Chess'}Opp"] = pct(r["instr_opposite"]) + "\\%"
                M[f"sc{tname}{'Cfour' if task == 'c4' else 'Chess'}Closed"] = pct(r["unrelated_closed"]) + "\\%"; M[f"sc{tname}{'Cfour' if task == 'c4' else 'Chess'}CI"] = ci(r["instr_correct_ci"])
            else:
                row += ["--"] * 5
        L.append(name + " & " + " & ".join(row) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]; write("table_chess_scale.tex", L)
    M["scNTrainCfour"] = f"{sc['c4']['n_train']:,}"; M["scNTrainChess"] = f"{sc['chess']['n_train']:,}"
    # depth sweep for the appendix
    L = ["\\begin{tabular}{llrrrr}", "\\toprule", "task & language model & \\multicolumn{4}{c}{blind instructions read correctly (\\%), at relative depth}\\\\", " & & 0.25 & 0.40 & 0.56 & 0.70\\\\", "\\midrule"]
    for task, tn in (("c4", "Connect Four"), ("chess", "chess")):
        for key, name in SIZES:
            if key in sc[task]:
                d = sc[task][key]["depths"]; L.append(f"{tn} & {name} & " + " & ".join(pct(d[f]["instr_correct"]) if f in d else "--" for f in ("0.25", "0.4", "0.5625", "0.7")) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]; write("table_chess_depth.tex", L)

# ------------------------------------------------------------------ the whole system through the library
for short, tag in (("Qwen2.5-3B-Instruct", "cs"),):
    s = js(f"chess_system_{short}.json")
    if not s: continue
    M[tag + "NTrainPrompts"] = f"{sum(s['n_train_prompts']['instructions'].values()) + sum(s['n_train_prompts']['questions'].values()) + s['n_train_prompts']['unrelated']:,}"
    M[tag + "NFit"] = "8,000"; M[tag + "FitMinutes"] = f"{(s.get('fit_steering_seconds', 0) + s.get('fit_answers_seconds', 0) + s.get('fit_port_write_seconds', 0)) / 60:.0f}"; M[tag + "Layer"] = f"{s['layer']}"; M[tag + "NLayers"] = f"{s['n_layers']}"
    if "instructions" in s:
        I = s["instructions"]; M[tag + "Right"] = pct(I["right_write"]) + "\\%"; M[tag + "RightCI"] = ci(I["right_write_ci"]); M[tag + "InstrUnrel"] = pct(I["seen_as_unrelated"]) + "\\%"
        for b, v in I["by_behaviour"].items(): M[tag + "Right" + b.title()] = pct(v, 0) + "\\%"
        for b, v in I["by_style"].items(): M[tag + "Style" + b.title()] = pct(v, 0) + "\\%"
    if "unrelated" in s:
        U = s["unrelated"]; M[tag + "Closed"] = pct(U["closed"]) + "\\%"; M[tag + "ClosedCI"] = ci(U["closed_ci"])
        for b, v in U["by_kind"].items(): M[tag + "Closed" + b.replace("_", " ").title().replace(" ", "")] = pct(v, 0) + "\\%"
    if "questions" in s:
        Q = s["questions"]; M[tag + "QAll"] = pct(s["questions_all"]["correct"]) + "\\%"; M[tag + "QN"] = str(s["questions_all"]["n"])
        QN = {"value": ("who is better", 3), "mate1": ("is there a mate in one", 2), "capture": ("is a capture available", 2), "check": ("is the mover in check", 2), "material": ("material balance", 3), "phase": ("phase of the game", 3), "piece": ("which piece will move", 6)}
        PA = s.get("probe_accuracy_test", {})
        L = ["\\begin{tabular}{lrrrrrr}", "\\toprule", "question & answers & $n$ & generated answer correct (\\%) & 95\\% & recognised (\\%) & probe alone (\\%)\\\\", "\\midrule"]
        for q, v in Q.items():
            L.append(f"{QN.get(q, (q, 0))[0]} & {QN.get(q, (q, '--'))[1]} & {v['n']} & {pct(v['correct'])} & {ci(v['correct_ci'])} & {pct(v['question_recognised'])} & {pct(PA[q]) if q in PA else '--'}\\\\"); M[tag + "Q" + q.title()] = pct(v["correct"], 0) + "\\%"
        L += ["\\bottomrule", "\\end{tabular}"]; write("table_chess_questions.tex", L)
    if "closed_gate_identical_replies" in s:
        c = s["closed_gate_identical_replies"]; M[tag + "IdenticalN"] = str(c["n"]); M[tag + "Identical"] = pct(c["identical"], 0) + "\\%" if c["identical"] is not None else "--"
        lt = s["latency_seconds"]; M[tag + "LatBase"] = f"{lt['base_12_tokens_median']:.2f}"; M[tag + "LatGraft"] = f"{lt['grafted_12_tokens_median']:.2f}"; M[tag + "LatExpert"] = f"{1000 * lt['expert_forward']:.0f}"
    if "writes" in s:
        W = s["writes"]; L = ["\\begin{tabular}{lrrrrrr}", "\\toprule", " & \\multicolumn{2}{c}{agrees with} & \\multicolumn{2}{c}{human move matched} & forcing move & cp\\\\",
                               "selected write & Maia-1100 & Maia-1900 & rated 1100 & rated 1900 & where a choice & loss\\\\", "\\midrule"]
        for k in ("full", "beginner", "club", "aggressive", "quiet", "rule: forcing", "rule: non-forcing", "public net maia-1100", "public net maia-1500"):
            if k in W:
                r = W[k]; nm = {"full": "none (full strength)", "public net maia-1100": "\\emph{the public Maia-1100}", "public net maia-1500": "\\emph{the public Maia-1500}", "rule: forcing": "\\emph{rule: best forcing move}", "rule: non-forcing": "\\emph{rule: best quiet move}"}.get(k, k)
                if k == "rule: forcing": L.append("\\midrule")
                L.append(f"{nm} & {pct(r['agree_maia1100'])} & {pct(r['agree_maia1900'])} & {pct(r['human_match_1100'])} & {pct(r['human_match_1900'])} & {pct(r['forcing_rate_where_choice'])} & {r['cp_loss']:.0f}\\\\")
        L += ["\\bottomrule", "\\end{tabular}"]; write("table_chess_writes.tex", L)
        for k, t in (("full", "Full"), ("beginner", "Beginner"), ("club", "Club"), ("aggressive", "Aggressive"), ("quiet", "Quiet")):
            if k in W:
                M[tag + "W" + t + "Cp"] = f"{W[k]['cp_loss']:.0f}"; M[tag + "W" + t + "AgreeLow"] = pct(W[k]["agree_maia1100"]) + "\\%"; M[tag + "W" + t + "MatchLow"] = pct(W[k]["human_match_1100"]) + "\\%"; M[tag + "W" + t + "Forcing"] = pct(W[k]["forcing_rate_where_choice"]) + "\\%"

# ------------------------------------------------------------------ the training-free graft on the solved game
cg = js("convex_graft.json")
if cg:
    for feat, tag in (("last hidden", "cgLast"), ("all taps", "cgAll")):
        b = cg["probe_features"][feat]["blind"]
        for q, v in b.items(): M[tag + q.title()] = pct(v["acc"]) + "\\%"
        M[tag + "Mean"] = pct(sum(v["acc"] for v in b.values()) / len(b)) + "\\%"
import re, glob
_pend = set()
for _f in glob.glob(os.path.join(HERE, "sections", "*.tex")):
    for _m in re.findall(r"\\((?:cs|sc|st|sk|rd|cr|cg|dl)[A-Z][A-Za-z]*)", open(_f).read()): _pend.add(_m)
M = {re.sub(r"\d", lambda m: WORDS[int(m.group())].title(), k): v for k, v in M.items()}          # no digits in LaTeX command names
_missing = sorted(k for k in _pend if k not in M)
for k in _missing: M[k] = "[pending]"
print("PENDING chess macros:", _missing)
open(os.path.join(GEN, "chess_numbers.tex"), "w").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")
print("chess macros:", len(M)); print(sorted(M))
