"""Routing on the chess prompts: stronger word-count baselines than the one in the main table.

A reviewer of the paper tried four further variants of the word-count router (a linear support-vector machine, character
n-grams and their unions); this script is that check, kept so the numbers quoted in the paper have a source. Every variant
is fitted on the fitting prompts with its penalty chosen by cross-validation there, scored once on the held-out chess
instructions, and compared with the language model's state by an exact McNemar test. The state classifier is refitted
from the cached states (it scores 91.0%; the run in the main table scored 92.0%). The tests are not corrected for the
number of comparisons. Needs cache/states_<model>.pt from experiment 43.

    python experiments/60_route_wordcount_variants.py     ->  results/route_wordcount_variants.json
"""
import os, json, numpy as np, torch, warnings
warnings.filterwarnings("ignore")
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from scipy.stats import binomtest
J=lambda f: json.load(open(os.path.join(ROOT,"data",f))); txt=lambda r: r["text"] if isinstance(r,dict) else r
names=["unrelated","question","beginner","club","full","aggressive","quiet"]
def rows(d): return [(txt(r),m) for m,v in d["instructions"].items() for r in v]+[(t,"question") for v in d["questions"].values() for t in v]+[(t,"unrelated") for v in d["unrelated"].values() for t in v]
tr,bl=rows(J("chess_prompts_train.json")),rows(J("chess_prompts_blind.json"))
norm=lambda t:"".join(c for c in t.lower() if c.isalnum() or c==" ").strip()
bs={norm(t) for t,_ in bl}
tr=[(t,k) for t,k in tr if norm(t) not in bs]
ytr=np.array([names.index(k) for _,k in tr]); Xtr=[t for t,_ in tr]
ins=[(t,names.index(k)) for t,k in bl if k not in("question","unrelated")]; Xi=[t for t,_ in ins]; yi=np.array([c for _,c in ins])
un=[t for t,k in bl if k=="unrelated"]
print("train",len(tr),"instr",len(yi),"unrel",len(un))
ok={}; OUT={"n_fit":len(tr),"n_instructions":int(len(yi)),"n_unrelated":len(un),"variants":{},"state":{},"paired_vs_3B":{}}
def run(name,vec,Cs=(0.1,1,10,100),clf="lr"):
    est=LogisticRegression(max_iter=3000,class_weight="balanced") if clf=="lr" else LinearSVC(class_weight="balanced")
    key="logisticregression__C" if clf=="lr" else "linearsvc__C"
    g=GridSearchCV(make_pipeline(vec,est),{key:list(Cs)},cv=5,n_jobs=2).fit(Xtr,ytr)
    p=g.predict(Xi); ok[name]=p==yi
    OUT["variants"][name]=dict(C=g.best_params_[key],cv=float(g.best_score_),instructions=float(ok[name].mean()),closed=float(np.mean(g.predict(un)==0)))
    print(f"{name:34s} C={g.best_params_[key]} cv={g.best_score_:.3f} instr={ok[name].mean():.3f} closed={np.mean(g.predict(un)==0):.3f}",flush=True)
run("word12 (paper)",TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True))
run("word12 svm",TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True),clf="svm",Cs=(0.01,0.1,1,10))
run("char_wb 2-5",TfidfVectorizer(analyzer="char_wb",ngram_range=(2,5),sublinear_tf=True))
run("word12+char_wb2-5",make_union(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True),TfidfVectorizer(analyzer="char_wb",ngram_range=(2,5),sublinear_tf=True)))
run("word12+char svm",make_union(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True),TfidfVectorizer(analyzer="char_wb",ngram_range=(2,5),sublinear_tf=True)),clf="svm",Cs=(0.01,0.1,1,10))
sc_res=json.load(open(os.path.join(ROOT,"results","scale_select_chess.json")))
for short in ("Qwen2.5-0.5B-Instruct","Qwen2.5-3B-Instruct"):
    S=torch.load(os.path.join(ROOT,"cache",f"states_{short}.pt")); depths=sc_res[short]["depths"]; fr=sorted(depths,key=float)
    j=max(range(len(fr)),key=lambda i:depths[fr[i]]["cv_accuracy"])
    f=lambda L: torch.stack([S["states"][t][j] for t in L]).float().numpy(); sc=StandardScaler().fit(f(Xtr))
    clf=LogisticRegression(C=depths[fr[j]]["C"],max_iter=3000,class_weight="balanced").fit(sc.transform(f(Xtr)),ytr)
    ok[short]=clf.predict(sc.transform(f(Xi)))==yi
    OUT["state"][short]=dict(depth=float(fr[j]),instructions=float(ok[short].mean()))
    print(short,"depth",fr[j],"instr",ok[short].mean(),"closed",np.mean(clf.predict(sc.transform(f(un)))==0),flush=True)
    del S
a="Qwen2.5-3B-Instruct"
for b in ok:
    if b==a: continue
    oa,ob=int((ok[a]&~ok[b]).sum()),int((~ok[a]&ok[b]).sum())
    OUT["paired_vs_3B"][b]=dict(difference_points=float(100*(ok[a].mean()-ok[b].mean())),only_3B=oa,only_other=ob,p=float(binomtest(oa,oa+ob,0.5).pvalue))
    print(f"3B - {b:30s} diff={100*(ok[a].mean()-ok[b].mean()):.1f} only3B={oa} onlyOther={ob} p={binomtest(oa,oa+ob,0.5).pvalue:.4f}")
json.dump(OUT,open(os.path.join(ROOT,"results","route_wordcount_variants.json"),"w"),indent=1)
