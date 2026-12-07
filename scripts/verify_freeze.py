"""Checks the plan hash, the frozen-code hash (protocol/frozen_code) and the release-code hash against protocol/FREEZE.json."""
import hashlib, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
fr = json.loads((ROOT / "protocol/FREEZE.json").read_text())
def h(files):
    s = hashlib.sha256()
    for f in files: s.update(f.name.encode()); s.update(f.read_bytes())
    return s.hexdigest()
plan = hashlib.sha256((ROOT / fr["plan_file"]).read_bytes()).hexdigest()
fc = ROOT / "protocol/frozen_code"
frozen = h([fc / "null_sim.py", fc / "q_compute.py", fc / "run_analysis.py", fc / "reliability.py"])
rel = h([ROOT / "scripts/null_sim.py", ROOT / "scripts/q_compute.py", ROOT / "scripts/run_analysis.py", ROOT / "src/reliability.py"])
print("plan   ", plan == fr["plan_sha256"])
print("frozen ", frozen == fr["code_sha256"])
print("release", rel == fr["code_sha256_release"])
