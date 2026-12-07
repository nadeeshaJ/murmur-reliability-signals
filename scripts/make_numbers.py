"""Writes LaTeX macros (numbers.tex) and Table I (table1.tex) from the frozen result tables."""
from pathlib import Path
import json, pandas as pd, numpy as np
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"; OUT = ROOT / "results" / "paper_numbers"; OUT.mkdir(parents=True, exist_ok=True)
L = pd.read_csv(R / "levels.csv"); C = pd.read_csv(R / "contrasts.csv")
au = pd.read_csv(R / "S1_error_auroc.csv").set_index("signal").error_auroc_mean
rr = pd.read_csv(R / "S1_rerecord.csv").set_index("signal")
cv = pd.read_csv(R / "S1_clean_vs_corrupted.csv")
ext = pd.read_csv(R / "external_zch.csv").set_index("signal")
th = pd.read_csv(R / "check_thresholds.csv")
summ = json.loads((R / "summary.json").read_text())
nul = pd.read_csv(ROOT / "results_null/null_sim_summary.csv")
m = {}
def lv(stream, q, sg, kind, col="share_caught"):
    return L[(L.stream == stream) & (L.q == q) & (L.signal == sg) & (L.kind == kind)][col].iloc[0]
def pct(x): return f"{100*x:.0f}"
def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
S = "S1_mix50"
for k in ["all", "fn", "fp"]:
    m[f"err{k}"] = f1(lv(S, .2, "M", k, "errors_per100"))
    for sg in ["M", "D", "Q", "A", "DQ", "Qmean", "R"]:
        m[f"sh{sg}{k}"] = pct(lv(S, .2, sg, k))
        m[f"ca{sg}{k}"] = f1(lv(S, .2, sg, k, "caught_per100"))
for k in ["all", "fn", "fp"]:
    m[f"errclean{k}"] = f1(lv("S0_clean", .2, "M", k, "errors_per100"))
    for sg in ["M", "D", "Q"]:
        m[f"shclean{sg}{k}"] = pct(lv("S0_clean", .2, sg, k))
for _, r in C[(C.stream == S) & (C.q == .2)].iterrows():
    key = f"{r.A}{r.B}{r.kind}"
    m[f"d{key}"] = f"{r.diff_per100:+.1f}" if r.kind != "fn" else f"{r.diff_per100:+.2f}"
    m[f"ci{key}"] = (f"{r.ci_lo:+.1f} to {r.ci_hi:+.1f}" if r.kind != "fn" else f"{r.ci_lo:+.2f} to {r.ci_hi:+.2f}")
    if r.kind == "all":
        m[f"p{key}"] = "$<$\\,0.001" if r.p_holm < 0.001 else f"$=$\\,{r.p_holm:.3f}"
# sensitivity ranges for D-M and Q-M across mix25/75, q10/30, clean
sens = C[(C.kind == "all") & (((C.stream.isin(["S1_mix25", "S1_mix75", "S0_clean"])) & (C.q == .2)) | ((C.stream == S) & (C.q != .2)))]
for a, b in [("D", "M"), ("Q", "M"), ("Q", "D")]:
    s = sens[(sens.A == a) & (sens.B == b)]
    m[f"rng{a}{b}"] = f"{s.diff_per100.min():+.1f} to {s.diff_per100.max():+.1f}"
    m[f"cimin{a}{b}"] = f"{s.ci_lo.min():+.1f}"; m[f"cimax{a}{b}"] = f"{s.ci_hi.max():+.1f}"
for k in ["QMall", "QDall", "DMall", "QMfn", "DMfn"]:
    v = float(m["d" + k]); m["abs" + k] = (f"{abs(v):.1f}" if k.endswith("all") else f"{abs(v):.2f}")
q = pd.read_csv(ROOT / "data/q_circor.csv")
qi = q[q.condition == "identity"].Q; q0 = q[q.condition == "white_0dB"].Q
m["qrecmedclean"], m["qrecmedwhite0"] = f2(qi.median()), f2(q0.median())
m["qrecpfiveclean"], m["qrecpninefiveclean"] = f2(qi.quantile(.05)), f2(qi.quantile(.95))
for sg in ["M", "D", "Q", "A", "DQ", "Qmean"]:
    m[f"au{sg}"] = f2(au[sg])
for sg in ["M", "D", "Q", "A", "R", "no_gate"]:
    m[f"rr{sg.replace('_','')}"] = f1(rr.loc[sg, "errors_after_per100"]); m[f"rrfn{sg.replace('_','')}"] = f2(rr.loc[sg, "fn_after_per100"])
for sg in ["Q", "D"]:
    c = cv[cv.signal == sg].set_index("part")
    m[f"cvclean{sg}"] = pct(c.loc["clean_part", "caught"] / c.loc["clean_part", "errors"])
    m[f"cvcorr{sg}"] = pct(c.loc["corrupted_part", "caught"] / c.loc["corrupted_part", "errors"])
m["corrshare"] = pct(cv[(cv.signal == "Q") & (cv.part == "corrupted_part")].errors.iloc[0] / cv[cv.signal == "Q"].errors.sum())
for sg in ["M", "D", "Q", "A"]:
    m[f"zn{sg}"] = f2(ext.loc[sg, "auroc_noisy_vs_clean"]); m[f"zc{sg}"] = f2(ext.loc[sg, "chd_error_auroc_clean"])
qm = summ["Q_median_by_condition"]
for c in ["identity", "white_10dB", "white_0dB", "dropout_20pct", "clip_p99"]:
    m["qmed" + c.replace("_", "").replace(".", "")] = f2(qm[c])
m["oofsensmin"] = f"{th.oof_sensitivity.min():.3f}"
m["thrmed"] = f"{th.threshold.median():.2f}"
m["nulltype"] = f"{nul.type1.max():.3f}"; m["nullcov"] = f"{nul.noncoverage.max():.3f}"
# clean-stream sensitivity/specificity of the monitored system
prev = 174 / 802
m["cleansens"] = f2(1 - lv("S0_clean", .2, "M", "fn", "errors_per100") / 100 / prev)
m["cleanspec"] = f2(1 - lv("S0_clean", .2, "M", "fp", "errors_per100") / 100 / (1 - prev))
# severe conditions
sev = ["S2_white_0dB", "S2_pink_0dB", "S2_dropout_20pct"]
e = [lv(s, .2, "M", "all", "errors_per100") for s in sev]
m["severrlo"], m["severrhi"] = f"{min(e):.0f}", f"{max(e):.0f}"
sh = [lv(s, .2, sg, "all") for s in sev for sg in ["M", "D", "Q", "A"]]
m["sevshlo"], m["sevshhi"] = pct(min(sh)), pct(max(sh))
fnm = [lv(s, .2, "M", "fn") for s in sev]
m["sevfnMlo"], m["sevfnMhi"] = pct(min(fnm)), pct(max(fnm))

ph = ROOT / "posthoc/logit_seed_sd.csv"
if ph.exists():
    lg = pd.read_csv(ph); sl = pd.read_csv(ROOT / "posthoc/score_location.csv")
    g = lambda st_, ver, kind: lg[(lg.stream == st_) & (lg.D_version.str.startswith(ver)) & (lg.kind == kind)].iloc[0]
    for kind in ["all", "fn", "fp"]:
        m[f"phlogit{kind}"] = pct(g("S1_mix50", "D_logit", kind).share_D)
        m[f"phloc{kind}"] = pct(sl[(sl.stream == "S1_mix50") & (sl.kind == kind)].share.iloc[0])
    m["phlogitcleanall"] = pct(g("S0_clean", "D_logit", "all").share_D)
    m["phloccleanall"] = pct(sl[(sl.stream == "S0_clean") & (sl.kind == "all")].share.iloc[0])
nc = ROOT / "posthoc/null_check_summary.csv"
if nc.exists():
    ncs = pd.read_csv(nc).set_index("design")
    m["phnulltype"] = f"{100*ncs.loc['independent','type1']:.1f}"; m["phnullcov"] = f"{100*ncs.loc['independent','noncoverage']:.1f}"
    m["phmcdiff"] = f"{ncs['max_abs_diff_exact_vs_mc'].max():.3f}"

def mac(k):  # LaTeX macro names: letters only
    t = k.replace("0", "zero").replace("1", "one").replace("2", "two").replace("5", "five").replace("9", "nine")
    return "\\N" + "".join(ch for ch in t if ch.isalpha())
import re as _re
def tex_sign(v):  # typographic minus/plus for signed numbers
    return _re.sub(r"(?<![\w$])([+-])(\d+(?:\.\d+)?)", lambda g: "$" + ("-" if g.group(1) == "-" else "+") + g.group(2) + "$", v)
lines = [f"\\newcommand{{{mac(k)}}}{{{tex_sign(v)}}}" for k, v in m.items()]
names = [mac(k) for k in m]; assert len(set(names)) == len(names), "macro clash"
(OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
json.dump(m, open(OUT / "numbers.json", "w"), indent=1)

# Table I
rows = [("S0_clean", "Clean audio"), ("S2_white_20dB", "White noise 20 dB"), ("S2_white_10dB", "White noise 10 dB"),
        ("S2_white_0dB", "White noise 0 dB"), ("S2_pink_10dB", "Pink noise 10 dB"), ("S2_pink_0dB", "Pink noise 0 dB"),
        ("S2_burst_5per10s", "Bursts 5/10 s"), ("S2_clip_p99", "Clipping 1\\%"), ("S2_dropout_5pct", "Dropout 5\\%"),
        ("S2_dropout_10pct", "Dropout 10\\%"), ("S2_dropout_20pct", "Dropout 20\\%"),
        ("S1_mix25", "Mixed, 25\\% corrupted"), ("S1_mix50", "Mixed, 50\\% (primary)"), ("S1_mix75", "Mixed, 75\\% corrupted")]
t = ["\\begin{table}[t]", "\\caption{Errors set aside at a 20\\% review budget, by recording condition}", "\\label{tab:cond}",
     "\\centering\\footnotesize\\setlength{\\tabcolsep}{3.2pt}", "\\begin{tabular}{lrrrrrrr}", "\\toprule",
     " & & \\multicolumn{3}{c}{All errors} & \\multicolumn{3}{c}{Missed}\\\\",
     "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}", "Condition & Err. & D & M & Q & D & M & Q\\\\", "\\midrule"]
for s, name in rows:
    vals = [f"{lv(s, .2, 'M', 'all', 'errors_per100'):.1f}"] + [pct(lv(s, .2, sg, "all")) for sg in "DMQ"] + [pct(lv(s, .2, sg, "fn")) for sg in "DMQ"]
    if s == "S1_mix25": t.append("\\midrule")
    t.append(f"{name} & " + " & ".join(vals) + "\\\\")
t += ["\\bottomrule", "\\end{tabular}", "\\par\\vspace{2pt}\\parbox{\\columnwidth}{\\scriptsize Err.: system errors per 100 encounters. All errors / Missed: share (\\%) of all errors / of missed murmurs among the 20\\% of encounters set aside by each signal (random selection: 20\\%). D, seed disagreement; M, margin; Q, recording quality. Means over 25 replicates (and 20 assignment draws for mixed streams).}",
      "\\end{table}"]
(OUT / "table1.tex").write_text("\n".join(t) + "\n")
print(len(m), "numbers"); print(json.dumps({k: m[k] for k in list(m)[:12]}))
