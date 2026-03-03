# Input Data

Keep large media files out of git history and place them locally under `data/`.

Option A (video):
- Put a clip at `data/clip.mp4`.

Option B (two frames):
- Put two images under `data/frames/` named `frame0.png` and `frame1.png` (or `.jpg` / `.jpeg`).

Run examples:

```bash
python scripts/run_flow.py --video data/clip.mp4 --idx0 100 --idx1 103 --out outputs/run1
```

```bash
python scripts/run_flow.py --frames data/frames --out outputs/run_frames
```
