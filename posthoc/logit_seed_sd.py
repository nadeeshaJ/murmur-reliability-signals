"""Post hoc (not in the frozen plan): seed disagreement measured on the logit scale instead of the probability scale.
Same frozen models, calibrators, thresholds, streams and abstention; only the D signal changes."""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import reliability as rl
from reliability import st, logit

enc, folds, rec = rl.load_cohort(); dev = enc.set_index("patient_id").label
z, key = rl.load_preds(); corrupt = rl.load_corrupt(z["run_ids"])
platt, thr, _ = rl.calibrate(z, key, dev)
S = rl.score_all(z, key, corrupt, platt, thr, enc)
pos = {pid: i for i, pid in enumerate(enc.patient_id)}; E = len(enc)
Dl = np.full_like(S["D"], np.nan)
for ci, c in enumerate(rl.CONDS):
    tids, prob, n = corrupt[c]
    for p in range(rl.NP):
        for o in range(rl.NO):
            for j in range(rl.NI):
                cal = []
                for s in rl.SEEDS:
                    k = key[(p, o, j, "crnn", s)]; ids = tids[k][: n[k]]
                    cal.append(platt[(p, o, "crnn", s)].transform(prob[k][: n[k]]))
                idx = np.array([pos[i] for i in ids])
                Dl[ci, p, j, idx] = logit(np.clip(np.stack(cal), 1e-6, 1 - 1e-6)).std(0)
qmin, qmean = rl.quality(enc, rec)
y = enc.label.to_numpy().astype(int); ind = enc.individual_id.astype(str).to_numpy()
idx_boot = st.bootstrap_indices(len(np.unique(ind)), 10_000, rl.SEED)
out = []
for name, A in [("S1_mix50", rl.assignments(E, 0.5)), ("S0_clean", np.zeros((1, E), int))]:
    for lab, D in [("D_prob (frozen)", S["D"]), ("D_logit (post hoc)", Dl)]:
        S2 = dict(S); S2["D"] = D
        R = rl.stream(S2, qmin, qmean, A, 0.2, signals=["M", "D"])
        lv, cp, _, err = rl.outcomes(R, y, ind, signals=["M", "D"], compare_pairs=(("D", "M"),), test=False, idx_boot=idx_boot)
        for kind in ["all", "fn", "fp"]:
            r = dict(stream=name, D_version=lab, kind=kind,
                     share_M=lv[(lv.signal == "M") & (lv.kind == kind)].share_caught.iloc[0],
                     share_D=lv[(lv.signal == "D") & (lv.kind == kind)].share_caught.iloc[0])
            c = cp[cp.kind == kind].iloc[0]; r.update(DminusM=c.diff_per100, lo=c.ci_lo, hi=c.ci_hi); out.append(r)
df = pd.DataFrame(out); df.to_csv(ROOT / "posthoc/logit_seed_sd.csv", index=False)
pd.set_option("display.width", 200); print(df.round(3).to_string())

# Mechanism check: score location alone, p(1-p) of the ensemble score (no disagreement information)
sb = S["sbar"]; P = sb * (1 - sb)
out2 = []
for name, A in [("S1_mix50", rl.assignments(E, 0.5)), ("S0_clean", np.zeros((1, E), int))]:
    S2 = dict(S); S2["D"] = P
    R = rl.stream(S2, qmin, qmean, A, 0.2, signals=["M", "D"])
    lv, cp, _, _ = rl.outcomes(R, y, ind, signals=["M", "D"], compare_pairs=(("D", "M"),), test=False, idx_boot=idx_boot)
    for kind in ["all", "fn", "fp"]:
        out2.append(dict(stream=name, signal="p(1-p) of ensemble score", kind=kind,
                         share=lv[(lv.signal == "D") & (lv.kind == kind)].share_caught.iloc[0]))
d2 = pd.DataFrame(out2); d2.to_csv(ROOT / "posthoc/score_location.csv", index=False); print(d2.round(3).to_string())
