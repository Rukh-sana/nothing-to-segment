"""Reproduce the audited pilot from the bundled genuine saved predictions."""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
steps = [
    ["scripts/audit_benchmark.py"],
    ["scripts/evaluate_verified.py", "--val", "work/pilot/pilot_val.jsonl", "work/pilot/scores_val.jsonl", "work/pilot/cands_val",
     "--test", "work/pilot/pilot_test.jsonl", "work/pilot/scores_test.jsonl", "work/pilot/cands_test",
     "--out", "audited_results/pilot", "--label", "Exploratory pilot (cached predictions)", "--n-boot", "1000"],
    ["-m", "unittest", "discover", "-s", "tests", "-p", "test_verified.py", "-v"],
    ["scripts/plot_audited.py"],
    ["scripts/calibration_triage.py"],
    ["-m", "unittest", "discover", "-s", "tests", "-p", "test_triage.py", "-v"]
]
for args in steps:
    print("\n$ python " + " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=root, check=True)
print("\nPASS: saved pilot reproduced and CPU validation tests complete. No fresh GPU inference was performed.", flush=True)
