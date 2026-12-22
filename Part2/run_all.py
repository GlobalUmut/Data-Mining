"""Rebuild the benchmark, refinements and decision audit in order."""
from pathlib import Path
import subprocess
import sys

for script in ("experiment.py", "refine.py", "evidence.py", "alerts.py", "investigate.py"):
    subprocess.run([sys.executable, str(Path(__file__).with_name(script))], check=True)
