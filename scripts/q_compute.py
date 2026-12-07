"""Recording-quality score Q (envelope periodicity) for CirCor (clean + 14 corruptions) and ZCHSound.
Label-free. Uses the frozen murmur-referral corruption and preprocessing code (read-only)."""
import sys, os, json, numpy as np, pandas as pd, soundfile as sf
from multiprocessing import Pool
R = os.environ.get("MURMUR_REFERRAL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "murmur-referral"))
sys.path.insert(0, R + "/src")
from murmur.corrupt import CONDITIONS_DEFAULT, apply, condition_seed, effective_snr_db
from murmur.preprocess import preprocess_signal
from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly
PP = json.load(open(R + "/configs/phase1.json"))["preprocess"]
FS = 4000; ENV_FS = 50; LAG = (0.3, 1.5)
LP = butter(4, 8, btype="low", fs=FS, output="sos")

def periodicity(y):
    e = np.abs(hilbert(np.asarray(y, np.float64)))
    e = np.exp(sosfiltfilt(LP, np.log(e + 1e-8)))
    e = resample_poly(e, 1, FS // ENV_FS); e = e - e.mean()
    if not np.isfinite(e).all() or e.std() == 0: return 0.0
    ac = np.correlate(e, e, "full")[len(e) - 1:]; ac = ac / ac[0]
    lo, hi = int(LAG[0] * ENV_FS), min(int(LAG[1] * ENV_FS), len(ac) - 1)
    return float(ac[lo:hi + 1].max()) if hi >= lo else 0.0

def read(path):
    x, fs = sf.read(path, dtype="int16", always_2d=True)
    return x.astype(np.float32).mean(1) / 32768.0, fs

def circor(row):
    rid, wav = row
    x, fs = read(f"{R}/data/raw/the-circor-digiscope-phonocardiogram-dataset-1.0.3/{wav}")
    clean = preprocess_signal(x, fs, PP); out = []
    for c in CONDITIONS_DEFAULT:
        y, _ = apply(x, fs, c, condition_seed(rid, c["name"]))
        p = preprocess_signal(y, fs, PP)
        out.append((rid, c["name"], periodicity(p), effective_snr_db(clean, p) if c["name"] != "identity" else np.inf))
    return out

def zch(row):
    uid, path = row
    x, fs = read(f"{R}/{path}")
    return (uid, periodicity(preprocess_signal(x, fs, PP)))

if __name__ == "__main__":
    which = sys.argv[1]
    if which == "circor":
        rec = pd.read_csv(R + "/data/derived/cohort_recordings.csv", dtype=str)
        a, b = int(sys.argv[2]), int(sys.argv[3]); out = f"q_circor_{a:05d}.csv"
        if os.path.exists(out): print("exists", out); sys.exit()
        sub = rec.iloc[a:b]
        with Pool(int(os.environ.get("NP", "3"))) as p: res = p.map(circor, list(zip(sub.recording_id, sub.wav)), chunksize=2)
        pd.DataFrame([r for rr in res for r in rr], columns=["recording_id", "condition", "Q", "eff_snr_filtered"]).to_csv(out + ".tmp", index=False)
        os.replace(out + ".tmp", out)
    else:
        m = pd.read_csv(R + "/external/zchsound_manifest.csv", dtype=str)
        with Pool(4) as p: res = p.map(zch, list(zip(m.unit_id, m.path)), chunksize=8)
        pd.DataFrame(res, columns=["unit_id", "Q"]).to_csv("q_zch.csv", index=False)
    print("done", which)
