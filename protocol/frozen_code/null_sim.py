"""Pre-freeze null simulation of the fixed-abstention design (analysis plan Section 8, check 5).
Real encounters, individuals, outer folds, 25 replicates x 20 draws; simulated errors and two exchangeable
signals (null true by construction) with persistent signal-specific components. No outcome labels are used."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import reliability as rl  # noqa: E402
from reliability import st  # noqa: E402


def fast_abstain(u, outer, q):
    """u: (draws, NP, NI, E) -> bool mask."""
    m = np.zeros(u.shape, bool)
    for p in range(rl.NP):
        for o in range(rl.NO):
            idx = np.where(outer[p] == o)[0]; k = int(np.ceil(q * len(idx) - 1e-12))
            sub = u[:, p][..., idx]                       # (draws, NI, n)
            top = np.argsort(-sub, axis=-1)[..., :k]
            mm = np.zeros(sub.shape, bool); np.put_along_axis(mm, top, True, axis=-1)
            view = m[:, p]                                # basic slice -> view
            view[..., idx] = mm
    return m


def main(n_sets=1000, n_draws=20):
    enc, folds, rec = rl.load_cohort()
    z, key = rl.load_preds()
    E = len(enc)
    pos = {pid: i for i, pid in enumerate(enc.patient_id)}
    outer = np.full((rl.NP, E), -1)
    for p in range(rl.NP):
        for o in range(rl.NO):
            k = key[(p, o, 0, "crnn", 0)]
            ids = z["test_ids"][k][z["test_ids"][k] != ""]
            outer[p, [pos[i] for i in ids]] = o
    ind = enc.individual_id.astype(str).to_numpy()
    idx_boot = st.bootstrap_indices(len(np.unique(ind)), 2000, rl.SEED)
    reps = n_draws * rl.NP * rl.NI
    rows = []
    for scen, sd_u in [("weak_persistent", 0.3), ("strong_persistent", 1.0)]:
        rng = np.random.default_rng([rl.SEED, int(sd_u * 10)])
        for b in range(n_sets):
            zlat = rng.standard_normal(E)
            w = rng.standard_normal((n_draws, rl.NP, rl.NI, E))
            err = rng.random(w.shape) < 1 / (1 + np.exp(-(-2.2 + 1.2 * zlat + 0.8 * w)))
            u1 = zlat + sd_u * rng.standard_normal(E) + 0.5 * rng.standard_normal(w.shape)
            u2 = zlat + sd_u * rng.standard_normal(E) + 0.5 * rng.standard_normal(w.shape)
            c1 = (err & fast_abstain(u1, outer, 0.2)).reshape(reps, E).astype(float)
            c2 = (err & fast_abstain(u2, outer, 0.2)).reshape(reps, E).astype(float)
            _, d, n = st.per_individual_diffs(c1, c2, ind, np.ones(E, bool))
            p = st.sign_flip_test(d, resolution=reps)
            lo, hi = st.cluster_bootstrap_ci(d, n, idx_boot)
            rows.append(dict(scenario=scen, rep=b, p=p, covers0=lo <= 0 <= hi))
    df = pd.DataFrame(rows)
    s = df.groupby("scenario").agg(type1=("p", lambda x: float(np.mean(x < 0.05))),
                                   noncoverage=("covers0", lambda x: float(1 - np.mean(x))), n=("p", "size"))
    out = ROOT / "results_null"; out.mkdir(exist_ok=True)
    df.to_csv(out / "null_sim.csv", index=False); s.to_csv(out / "null_sim_summary.csv")
    print(s)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
