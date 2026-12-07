"""Post hoc verification of the null simulation (not part of the frozen analysis).
(a) Independent Monte Carlo sign-flip test vs the frozen exact (lattice) test on budgeted null datasets.
(b) Same frozen test on null datasets with independent (non-budgeted) selection: should be ~nominal."""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import reliability as rl, null_sim as ns
from reliability import st

def mc_signflip(d, n_perm=20000, seed=0):
    """Independent implementation: two-sided Monte Carlo sign-flip p-value for sum(d)."""
    rng = np.random.default_rng(seed); obs = abs(d.sum())
    s = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    return (1 + np.sum(np.abs(s @ d) >= obs - 1e-12)) / (n_perm + 1)

enc, _, _ = rl.load_cohort(); z, key = rl.load_preds(); E = len(enc)
pos = {p: i for i, p in enumerate(enc.patient_id)}; outer = np.full((5, E), -1)
for p in range(5):
    for o in range(5):
        k = key[(p, o, 0, "crnn", 0)]; ids = z["test_ids"][k][z["test_ids"][k] != ""]; outer[p, [pos[i] for i in ids]] = o
ind = enc.individual_id.astype(str).to_numpy(); allp = np.ones(E, bool)
idx_boot = st.bootstrap_indices(len(np.unique(ind)), 2000, rl.SEED)
rng = np.random.default_rng(20261208)
rows = []
for design in ["budgeted", "independent"]:
    for b in range(1000 if design == "independent" else 40):
        zl = rng.standard_normal(E); w = rng.standard_normal((20, 5, 5, E))
        err = rng.random(w.shape) < 1 / (1 + np.exp(-(-2.2 + 1.2 * zl + 0.8 * w)))
        if design == "budgeted":
            u1 = zl + rng.standard_normal(E) + 0.5 * rng.standard_normal(w.shape)
            u2 = zl + rng.standard_normal(E) + 0.5 * rng.standard_normal(w.shape)
            m1, m2 = ns.fast_abstain(u1, outer, 0.2), ns.fast_abstain(u2, outer, 0.2)
        else:
            m1, m2 = rng.random(w.shape) < 0.2, rng.random(w.shape) < 0.2
        c1 = (err & m1).reshape(500, E).astype(float); c2 = (err & m2).reshape(500, E).astype(float)
        _, d, n = st.per_individual_diffs(c1, c2, ind, allp)
        p_exact = st.sign_flip_test(d, resolution=500)
        lo, hi = st.cluster_bootstrap_ci(d, n, idx_boot)
        row = dict(design=design, rep=b, p_exact=p_exact, covers0=lo <= 0 <= hi)
        if design == "budgeted" or b < 40:
            row["p_mc"] = mc_signflip(d, seed=b)
        rows.append(row)
df = pd.DataFrame(rows); df.to_csv(ROOT / "posthoc/null_check.csv", index=False)
s = df.groupby("design").agg(n=("p_exact", "size"), type1=("p_exact", lambda x: float(np.mean(x < 0.05))),
                             noncoverage=("covers0", lambda x: float(1 - np.mean(x))), mean_p=("p_exact", "mean"))
mc = df.dropna(subset=["p_mc"]); s["max_abs_diff_exact_vs_mc"] = mc.groupby("design").apply(lambda g: float(np.max(np.abs(g.p_exact - g.p_mc))))
s.to_csv(ROOT / "posthoc/null_check_summary.csv"); print(s.to_string())
