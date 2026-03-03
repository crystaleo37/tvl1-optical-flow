# TV-L1 Optical Flow

NumPy implementation of the TV-L1 variational optical flow method (Zach, Pock & Bischof, DAGM 2007).

## Reproducibility

Install:

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows
pip install -U pip
pip install -e ".[dev]"
```

Run tests:

```bash
pytest -q
```

Run CLI examples:

```bash
python scripts/run_flow.py --video data/clip.mp4 --idx0 100 --idx1 103 --out outputs/run1
python scripts/run_flow.py --frames data/frames --out outputs/run_frames
```

Outputs are written to the folder passed with `--out` (default: `outputs/run1`).

## Report

The compiled report is at `reports/report.pdf`. To recompile from source:

```bash
pdflatex -output-directory reports reports/report.tex
```
