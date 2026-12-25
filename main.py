"""Compatibility entry point for the audited CPU replay."""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(root / "reproduce_pilot.py")], cwd=root, check=True)
