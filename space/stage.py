"""Assemble the Hugging Face Space folder: only the files the Scenario Studio needs.

    python space/stage.py OUT_DIR        then upload OUT_DIR to the Space (see space/README.md)
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FILES = ["requirements-lock.txt", "LICENSE", "models/sa_final.pt", "models/ma_final.pt",
         "scripts/__init__.py", "scripts/scenario_studio.py", "scripts/scenario_studio.html"]
PACKAGES = ["atc_agent", "core", "bluesky_gym", "bluesky_zoo"]

out = Path(sys.argv[1])
if out.exists():
    shutil.rmtree(out)
tracked = subprocess.run(["git", "ls-files", *PACKAGES], cwd=REPO, capture_output=True, text=True,
                         check=True).stdout.split()
for f in FILES + tracked:
    (out / f).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO / f, out / f)
for f in ("Dockerfile", "README.md"):
    shutil.copy2(REPO / "space" / f, out / f)
print(f"{len(FILES) + len(tracked) + 2} files in {out}")
