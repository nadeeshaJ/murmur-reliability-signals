"""Label-free reliability signals for the frozen CRNN three-seed ensemble (analysis plan, frozen 2026-12-07).

Stage 1 (label-free except development labels for calibration/threshold): scores, decisions, signals,
abstention sets. Stage 2 (outcomes): joins outer-test labels. Frozen murmur-referral code is imported read-only.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Location of the murmur-referral v1.0.0 repository (with its prediction deposit unpacked into it).
MR = Path(os.environ.get("MURMUR_REFERRAL_DIR", ROOT.parent / "murmur-referral")).resolve()
sys.path.insert(0, str(MR / "src"))
from murmur.calibration import Platt, sensitivity_threshold, logit  # noqa: E402  (frozen, read-only)
from murmur import stats as st  # noqa: E402

ARCHS = ["wave_cnn", "spec_cnn", "crnn"]
SEEDS = [0, 1, 2]
NP, NO, NI = 5, 5, 5
CONDS = ["identity", "white_20dB", "white_10dB", "white_0dB", "pink_20dB", "pink_10dB", "pink_0dB",
         "burst_2per10s", "burst_5per10s", "clip_p99.9", "clip_p99.5", "clip_p99",
         "dropout_5pct", "dropout_10pct", "dropout_20pct"]
SIGNALS = ["M", "D", "Q", "A", "DQ", "Qmean"]
SEED = 20261207


# ------------------------------------------------------------------ loading
def load_cohort():
    enc = pd.read_csv(MR / "data/derived/cohort_encounters.csv", dtype={"patient_id": str, "individual_id": str})
    enc = enc.reset_index(drop=True)
    folds = pd.read_csv(MR / "data/derived/folds.csv", dtype={"patient_id": str, "individual_id": str})
    rec = pd.read_csv(MR / "data/derived/cohort_recordings.csv", dtype={"patient_id": str})
    return enc, folds, rec


def load_preds():
    z = np.load(ROOT / "data/clean_preds.npz")
    key = {}
    for k, rid in enumerate(z["run_ids"]):
        p, o, i, *a, s = rid.split("_")
        key[(int(p[1:]), int(o[1:]), int(i[1:]), "_".join(a), int(s[1:]))] = k
    return z, key


def load_corrupt(run_ids):
    out = {}
    for c in CONDS:
        z = np.load(MR / f"runs_corrupt/{c}.npz")
        assert list(z["run_ids"]) == list(run_ids)
        out[c] = (z["test_ids"], z["prob"], z["n"])
    return out


# ------------------------------------------------------------------ stage 1
def calibrate(z, key, dev_label):
    """Platt per (p, o, arch, seed) on pooled inner OOF (as frozen); ensemble threshold per (p, o)."""
    platt, thr, oof_sens = {}, {}, {}
    for p in range(NP):
        for o in range(NO):
            cal_oof = {}
            for a in ARCHS:
                for s in SEEDS:
                    ids, raw = [], []
                    for j in range(NI):
                        k = key[(p, o, j, a, s)]
                        m = z["oof_ids"][k] != ""
                        ids.append(z["oof_ids"][k][m]); raw.append(z["oof_prob"][k][m])
                    ids, raw = np.concatenate(ids), np.concatenate(raw)
                    pl = Platt().fit(raw, dev_label[ids].to_numpy())
                    platt[(p, o, a, s)] = pl
                    cal_oof[(a, s)] = (ids, pl.transform(raw))
            ids0 = cal_oof[("crnn", 0)][0]
            for s in SEEDS:
                assert (cal_oof[("crnn", s)][0] == ids0).all()
            sbar = np.mean([cal_oof[("crnn", s)][1] for s in SEEDS], 0)
            y = dev_label[ids0].to_numpy()
            thr[(p, o)] = sensitivity_threshold(sbar, y, 0.90)
            oof_sens[(p, o)] = float(np.mean(sbar[y == 1] >= thr[(p, o)]))
    return platt, thr, oof_sens


def score_all(z, key, corrupt, platt, thr, enc):
    """Arrays over (cond, p, j, enc): system score, decision, margin M, seed SD D, architecture SD A; outer fold per (p, enc)."""
    pos = {pid: i for i, pid in enumerate(enc.patient_id)}
    E, C = len(enc), len(CONDS)
    sbar = np.full((C, NP, NI, E), np.nan); dec = np.zeros((C, NP, NI, E), bool)
    M = np.full_like(sbar, np.nan); D = np.full_like(sbar, np.nan); A = np.full_like(sbar, np.nan)
    outer = np.full((NP, E), -1)
    for ci, c in enumerate(CONDS):
        tids, prob, n = corrupt[c]
        for p in range(NP):
            for o in range(NO):
                for j in range(NI):
                    cal = {}
                    for a in ARCHS:
                        for s in SEEDS:
                            k = key[(p, o, j, a, s)]
                            ids = tids[k][: n[k]]
                            cal[(a, s)] = platt[(p, o, a, s)].transform(prob[k][: n[k]])
                    idx = np.array([pos[i] for i in ids])
                    if ci == 0:
                        outer[p, idx] = o
                    seeds = np.stack([cal[("crnn", s)] for s in SEEDS])
                    sb = seeds.mean(0)
                    archm = np.stack([np.mean([cal[(a, s)] for s in SEEDS], 0) for a in ARCHS])
                    t = thr[(p, o)]
                    sbar[ci, p, j, idx] = sb
                    dec[ci, p, j, idx] = sb >= t
                    M[ci, p, j, idx] = np.abs(logit(sb) - logit(t))
                    D[ci, p, j, idx] = seeds.std(0)
                    A[ci, p, j, idx] = archm.std(0)
    assert np.isfinite(sbar).all() and (outer >= 0).all()
    return dict(sbar=sbar, dec=dec, M=M, D=D, A=A, outer=outer)


def quality(enc, rec):
    q = pd.read_csv(ROOT / "data/q_circor.csv")
    q = q.merge(rec[["recording_id", "patient_id"]], on="recording_id")
    qmin = q.groupby(["condition", "patient_id"]).Q.min().unstack().reindex(index=CONDS, columns=enc.patient_id)
    qmean = q.groupby(["condition", "patient_id"]).Q.mean().unstack().reindex(index=CONDS, columns=enc.patient_id)
    assert qmin.notna().all().all()
    return qmin.to_numpy(), qmean.to_numpy()


def assignments(E, frac_corrupt, n_draws=20, seed=SEED):
    """(draw, enc) -> condition index; 0 = clean, else uniform over the 14 corruptions."""
    rng = np.random.default_rng([seed, int(round(frac_corrupt * 100))])
    corrupt = rng.random((n_draws, E)) < frac_corrupt
    which = rng.integers(1, len(CONDS), size=(n_draws, E))
    return np.where(corrupt, which, 0)


def unreliability(sig, S, qmin, qmean, cond_idx):
    """Per (p, j, enc) for the given per-encounter condition (cond_idx: (enc,)). Larger = less reliable."""
    e = np.arange(S["sbar"].shape[-1])
    if sig == "M":
        return -S["M"][cond_idx, :, :, e].transpose(1, 2, 0)
    if sig == "D":
        return S["D"][cond_idx, :, :, e].transpose(1, 2, 0)
    if sig == "A":
        return S["A"][cond_idx, :, :, e].transpose(1, 2, 0)
    if sig in ("Q", "Qmean"):
        q = (qmin if sig == "Q" else qmean)[cond_idx, e]
        return np.broadcast_to(-q, (NP, NI, len(e))).copy()
    raise ValueError(sig)


def abstain(u, outer, q, rng):
    """u: (NP, NI, E) unreliability. Within each (p, outer fold, j) set aside the top ceil(q*n). Returns bool mask
    and per-(p, j, enc) set-aside probability k/n (for the random comparator)."""
    mask = np.zeros(u.shape, bool); frac = np.zeros(u.shape)
    tie = rng.random(u.shape) * 1e-9
    for p in range(NP):
        for o in range(NO):
            idx = np.where(outer[p] == o)[0]
            n = len(idx); k = int(np.ceil(q * n - 1e-12))
            for j in range(NI):
                v = u[p, j, idx] + tie[p, j, idx]
                top = idx[np.argsort(-v, kind="stable")[:k]]
                mask[p, j, top] = True
                frac[p, j, idx] = k / n
    return mask, frac


def rank_within(u, outer):
    r = np.zeros(u.shape)
    for p in range(NP):
        for o in range(NO):
            idx = np.where(outer[p] == o)[0]
            for j in range(NI):
                r[p, j, idx] = pd.Series(u[p, j, idx]).rank(pct=True).to_numpy()
    return r


def stream(S, qmin, qmean, assign, q, signals=SIGNALS):
    """For a stream defined by assign (draws, E): stacked over draws -> arrays (draw, p, j, E)."""
    rng = np.random.default_rng(SEED)
    out = {s: [] for s in signals}; uu = {s: [] for s in signals}; dec, decclean, frac, cond = [], [], [], []
    for d in range(assign.shape[0]):
        ci = assign[d]
        e = np.arange(len(ci))
        dec.append(S["dec"][ci, :, :, e].transpose(1, 2, 0))
        decclean.append(S["dec"][0])
        cond.append(ci)
        us = {}
        for sg in signals:
            if sg == "DQ":
                u = rank_within(us["D"], S["outer"]) + rank_within(us["Q"], S["outer"])
            else:
                u = unreliability(sg, S, qmin, qmean, ci)
            us[sg] = u
            m, f = abstain(u, S["outer"], q, rng)
            out[sg].append(m); uu[sg].append(u)
        frac.append(f)
    res = {sg: np.stack(v) for sg, v in out.items()}
    res["u"] = {sg: np.stack(v) for sg, v in uu.items()}
    res.update(dec=np.stack(dec), decclean=np.stack(decclean), frac=np.stack(frac), cond=np.stack(cond))
    return res


# ------------------------------------------------------------------ stage 2 (labels)
def outcomes(R, y, ind, signals=SIGNALS, compare_pairs=(("Q", "M"), ("Q", "D"), ("D", "M")), test=True, idx_boot=None):
    """Errors caught per 100 encounters (all / FN / FP), contrasts with individual-clustered inference."""
    err = R["dec"] != y[None, None, None, :]
    fn = err & (y == 1)[None, None, None, :]; fp = err & (y == 0)[None, None, None, :]
    E = len(y); reps = err.shape[0] * err.shape[1] * err.shape[2]
    flat = lambda a: a.reshape(reps, E).astype(float)
    rows, caught = [], {}
    tot = {k: flat(v).mean(0) for k, v in dict(all=err, fn=fn, fp=fp).items()}
    for sg in list(signals) + ["R"]:
        for kind, ev in dict(all=err, fn=fn, fp=fp).items():
            c = flat(ev) * R["frac"].reshape(reps, E) if sg == "R" else flat(ev & R[sg])
            caught[(sg, kind)] = c
            rows.append(dict(signal=sg, kind=kind, errors_per100=100 * tot[kind].mean(),
                             caught_per100=100 * c.mean(), share_caught=c.mean() / max(tot[kind].mean(), 1e-12)))
    levels = pd.DataFrame(rows)
    comps = []
    if idx_boot is None:
        idx_boot = st.bootstrap_indices(len(np.unique(ind)), 10_000, SEED)
    allp = np.ones(E, bool)
    for kind in ["all", "fn", "fp"]:
        for a, b in compare_pairs:
            ids, d, n = st.per_individual_diffs(caught[(a, kind)], caught[(b, kind)], ind, allp)
            est = st.mean_diff(d, n) * 100
            lo, hi = st.cluster_bootstrap_ci(d, n, idx_boot)
            p = st.sign_flip_test(d, resolution=reps) if (test and kind == "all") else np.nan
            comps.append(dict(kind=kind, A=a, B=b, diff_per100=est, ci_lo=lo * 100, ci_hi=hi * 100,
                              diff_count_per_802=est * E / 100, p=p))
    comps = pd.DataFrame(comps)
    m = comps.kind == "all"
    comps.loc[m, "p_holm"] = st.holm(comps.loc[m, "p"].to_numpy())
    return levels, comps, caught, err


def error_auroc(R_u, err):
    """Mean over replicates of AUROC(unreliability -> error)."""
    from sklearn.metrics import roc_auc_score
    vals = []
    for d in range(err.shape[0]):
        for p in range(NP):
            for j in range(NI):
                e = err[d, p, j]
                if 0 < e.sum() < len(e):
                    vals.append(roc_auc_score(e, R_u[d, p, j]))
    return float(np.mean(vals)), float(np.std(vals))
