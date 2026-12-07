"""Packs the final-epoch encounter probabilities of the 1,125 murmur-referral runs into data/clean_preds.npz."""
import os, glob
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
R = Path(os.environ.get("MURMUR_REFERRAL_DIR", ROOT.parent / "murmur-referral"))
runs = sorted(glob.glob(str(R / "runs/p*_o*_i*_*_s[0-9]")))
ids, oi, op, ti, tp = [], [], [], [], []
for d in runs:
    z = np.load(os.path.join(d, "preds.npz"))
    ids.append(os.path.basename(d)); oi.append(z["oof_ids"]); op.append(z["oof_prob"][-1]); ti.append(z["test_ids"]); tp.append(z["test_prob"][-1])
no, nt = max(map(len, oi)), max(map(len, ti))
OI = np.full((len(runs), no), "", "<U5"); OP = np.full((len(runs), no), np.nan)
TI = np.full((len(runs), nt), "", "<U5"); TP = np.full((len(runs), nt), np.nan)
for k in range(len(runs)):
    OI[k, :len(oi[k])] = oi[k]; OP[k, :len(op[k])] = op[k]; TI[k, :len(ti[k])] = ti[k]; TP[k, :len(tp[k])] = tp[k]
np.savez_compressed(ROOT / "data/clean_preds.npz", run_ids=np.array(ids), oof_ids=OI, oof_prob=OP, test_ids=TI, test_prob=TP)
print(len(runs), "runs packed")
