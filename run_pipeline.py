"""Rebuild the whole project: raw data -> model dataset -> models -> figures -> report."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PDF = Path.home() / "Downloads" / "WasteWater_Re.pdf"

steps = []
if PDF.exists():
    steps.append(["src/extract_dataset.py", str(PDF)])
steps += [["src/preprocess.py"], ["src/train.py"], ["src/charts.py"], ["src/make_report.py"]]

for step in steps:
    print(f"\n>>> python {' '.join(step)}")
    subprocess.run([sys.executable, str(ROOT / step[0]), *step[1:]], cwd=ROOT / "src", check=True)
print("\nDone. Launch the website with:  streamlit run app/streamlit_app.py")
