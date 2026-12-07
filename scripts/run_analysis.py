"""Frozen analysis. Usage: python scripts/run_analysis.py --labels sim|real
sim: outer-test outcomes replaced by simulated labels (dry run, before the code hash is recorded).
real: joins the CirCor murmur labels (only after FREEZE.json holds the code hash)."""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import reliability as rl  # noqa: E402
from reliability import st  # noqa: E402


def code_hash():
    h = hashlib.sha256()
    for f in sorted([ROOT / "src/reliability.py", ROOT / "scripts/run_analysis.py", ROOT / "scripts/null_sim.py",
                     ROOT / "scripts/q_compute.py"]):
        h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", choices=["sim", "real"], required=True)
    args = ap.parse_args()
    out = ROOT / ("results" if args.labels == "real" else "results_sim"); out.mkdir(exist_ok=True)
    if args.labels == "real":
        fr = json.loads((ROOT / "protocol/FREEZE.json").read_text())
        assert code_hash() in (fr.get("code_sha256"), fr.get("code_sha256_release")), "code hash does not match FREEZE.json"

    enc, folds, rec = rl.load_cohort()
    dev_label = enc.set_index("patient_id").label
    z, key = rl.load_preds()
    corrupt = rl.load_corrupt(z["run_ids"])
    platt, thr, oof_sens = rl.calibrate(z, key, dev_label)
    pd.DataFrame([dict(partition=p, outer=o, threshold=thr[(p, o)], oof_sensitivity=oof_sens[(p, o)]) for (p, o) in thr]
                 ).to_csv(out / "check_thresholds.csv", index=False)
    assert min(oof_sens.values()) >= 0.90, "pre-freeze check 1 failed"
    S = rl.score_all(z, key, corrupt, platt, thr, enc)
    qmin, qmean = rl.quality(enc, rec)
    E = len(enc)

    y_real = enc.label.to_numpy().astype(int)
    y = y_real if args.labels == "real" else (np.random.default_rng(1).random(E) < 0.217).astype(int)
    ind = enc.individual_id.astype(str).to_numpy()
    idx_boot = st.bootstrap_indices(len(np.unique(ind)), 10_000, rl.SEED)

    summary = {"labels": args.labels, "code_sha256": code_hash(), "oof_sens_min": min(oof_sens.values())}
    all_levels, all_comps = [], []

    def run(name, assign, q, test=False, extra=None):
        R = rl.stream(S, qmin, qmean, assign, q)
        lv, cp, caught, err = rl.outcomes(R, y, ind, test=test, idx_boot=idx_boot)
        lv.insert(0, "stream", name); cp.insert(0, "stream", name); lv.insert(1, "q", q); cp.insert(1, "q", q)
        all_levels.append(lv); all_comps.append(cp)
        return R, caught, err

    # primary stream S1 (50% corrupted), q = 0.20, confirmatory tests
    A50 = rl.assignments(E, 0.5)
    R1, caught1, err1 = run("S1_mix50", A50, 0.20, test=True)
    for q in (0.10, 0.30):
        run("S1_mix50", A50, q)
    for f in (0.25, 0.75):
        run(f"S1_mix{int(f*100)}", rl.assignments(E, f), 0.20)
    run("S0_clean", np.zeros((1, E), int), 0.20)
    for ci, c in enumerate(rl.CONDS[1:], start=1):
        run(f"S2_{c}", np.full((1, E), ci), 0.20)

    # error-detection AUROC and risk-coverage (S1)
    au = []
    for sg in rl.SIGNALS:
        m, s = rl.error_auroc(R1["u"][sg], err1)
        au.append(dict(signal=sg, error_auroc_mean=m, error_auroc_sd=s))
    pd.DataFrame(au).to_csv(out / "S1_error_auroc.csv", index=False)
    rc = []
    rng = np.random.default_rng(rl.SEED)
    reps = err1.shape[0] * rl.NP * rl.NI
    for cov in np.round(np.arange(0.5, 1.0001, 0.05), 2):
        for sg in ["M", "D", "Q", "A"]:
            ms = np.stack([rl.abstain(R1["u"][sg][d], S["outer"], 1 - cov, rng)[0] for d in range(err1.shape[0])])
            kept = ~ms
            rc.append(dict(signal=sg, coverage=cov, error_rate_retained=float((err1 & kept).sum() / kept.sum()),
                           fn_rate_retained=float((err1 & kept & (y == 1)).sum() / kept.sum())))
        rc.append(dict(signal="R", coverage=cov, error_rate_retained=float(err1.mean()),
                       fn_rate_retained=float((err1 & (y == 1)).mean())))
    pd.DataFrame(rc).to_csv(out / "S1_risk_coverage.csv", index=False)

    # clean vs corrupted encounters within S1; re-record scenario; age
    cond = R1["cond"][:, None, None, :] * np.ones((1, rl.NP, rl.NI, 1), int)
    corr = cond > 0
    errclean = R1["decclean"] != y
    rows, rr, age = [], [], []
    for sg in ["M", "D", "Q", "A", "DQ", "Qmean"]:
        m = R1[sg]
        for part, sel in [("clean_part", ~corr), ("corrupted_part", corr)]:
            rows.append(dict(signal=sg, part=part, errors=float((err1 & sel).sum() / reps),
                             caught=float((err1 & sel & m).sum() / reps),
                             fn_caught=float((err1 & sel & m & (y == 1)).sum() / reps),
                             fn_errors=float((err1 & sel & (y == 1)).sum() / reps)))
        after = (err1 & ~m) | (errclean & m)
        rr.append(dict(signal=sg, errors_after_per100=100 * after.mean(),
                       fn_after_per100=100 * (after & (y == 1)).mean()))
        for g in ["Infant", "Child", "Adolescent", "Neonate"]:
            gm = (enc.age_group.to_numpy() == g) & (y == 1)
            fnm = err1 & gm
            age.append(dict(signal=sg, age_group=g, fn_errors=float(fnm.sum() / reps),
                            fn_caught=float((fnm & m).sum() / reps)))
    fr = R1["frac"]
    rr.append(dict(signal="R", errors_after_per100=100 * float(((1 - fr) * err1 + fr * errclean).mean()),
                   fn_after_per100=100 * float((((1 - fr) * err1 + fr * errclean) * (y == 1)).mean())))
    rr.append(dict(signal="no_gate", errors_after_per100=100 * err1.mean(), fn_after_per100=100 * (err1 & (y == 1)).mean()))
    pd.DataFrame(rows).to_csv(out / "S1_clean_vs_corrupted.csv", index=False)
    pd.DataFrame(rr).to_csv(out / "S1_rerecord.csv", index=False)
    pd.DataFrame(age).to_csv(out / "S1_age.csv", index=False)

    pd.concat(all_levels).to_csv(out / "levels.csv", index=False)
    pd.concat(all_comps).to_csv(out / "contrasts.csv", index=False)

    # external (ZCHSound), descriptive
    zz = np.load(ROOT / "data/zchsound_scores.npz")
    lab = pd.read_csv(rl.MR / "external/zchsound_labels.csv").set_index("unit_id").loc[zz["unit_ids"]]
    qz = pd.read_csv(ROOT / "data/q_zch.csv").set_index("unit_id").loc[zz["unit_ids"]].Q.to_numpy()
    noisy = (lab.subset == "noisy").to_numpy(); chd = lab.label.to_numpy()
    from sklearn.metrics import roc_auc_score
    rid = {r: k for k, r in enumerate(zz["run_ids"])}
    ext = {sg: [] for sg in ["M", "D", "A", "Q"]}; flag, flag_kept = [], {sg: [] for sg in ["M", "D", "A", "Q"]}
    err_auc = {sg: [] for sg in ["M", "D", "A", "Q"]}
    for p in range(rl.NP):
        for o in range(rl.NO):
            for j in range(rl.NI):
                cal = {(a, s): platt[(p, o, a, s)].transform(zz["prob"][rid[f"p{p}_o{o}_i{j}_{a}_s{s}"]])
                       for a in rl.ARCHS for s in rl.SEEDS}
                seeds = np.stack([cal[("crnn", s)] for s in rl.SEEDS]); sb = seeds.mean(0)
                archm = np.stack([np.mean([cal[(a, s)] for s in rl.SEEDS], 0) for a in rl.ARCHS])
                t = thr[(p, o)]; dec = sb >= t
                u = {"M": -np.abs(rl.logit(sb) - rl.logit(t)), "D": seeds.std(0), "A": archm.std(0), "Q": -qz}
                flag.append(dec.mean())
                e = dec != chd
                for sg, v in u.items():
                    ext[sg].append(roc_auc_score(noisy, v))
                    err_auc[sg].append(roc_auc_score(e[~noisy], v[~noisy]))
                    k = int(np.ceil(0.2 * len(v))); keep = np.ones(len(v), bool)
                    keep[np.argsort(-v, kind="stable")[:k]] = False
                    flag_kept[sg].append(dec[keep].mean())
    pd.DataFrame([dict(signal=sg, auroc_noisy_vs_clean=np.mean(ext[sg]), chd_error_auroc_clean=np.mean(err_auc[sg]),
                       flag_rate_all=np.mean(flag), flag_rate_retained_q20=np.mean(flag_kept[sg]),
                       noisy_share_in_setaside=None) for sg in ext]).to_csv(out / "external_zch.csv", index=False)
    summary["Q_median_by_condition"] = {c: float(np.median(qmin[ci])) for ci, c in enumerate(rl.CONDS)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(pd.concat(all_comps).query("stream=='S1_mix50' and q==0.2").to_string())
    print(pd.concat(all_levels).query("stream=='S1_mix50' and q==0.2").to_string())


if __name__ == "__main__":
    main()
