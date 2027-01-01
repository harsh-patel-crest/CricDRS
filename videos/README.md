# Input Videos

Put delivery clips (`.mp4`, `.mov`, `.m4v`, `.avi`, `.mkv`, `.webm`) in this folder.
Media files in this folder and generated outputs under `results/` are ignored by Git.

Run from the repo root (CLI calls with arguments do not prompt or pause):

- Double-click `run.bat` (prompts for input and output paths; press Enter for defaults `videos` and `results`)
- Positional paths: `run.bat "D:\path\to\videos" "D:\path\to\results"`
- Named flags: `run.bat --input "D:\path\to\videos" --output "D:\path\to\results" --device cuda:0`
- Direct Python CLI (with venv active): `python run_batch.py --input "D:\path\to\videos" --output "D:\path\to\results"`
- Extra flags: `--check`, `--device cpu`, `--model-dir <path>`, `--ball-input 3frame|rgb`, `--only name1 name2`, `--no-resume`, `--no-zip`

When placed inside or alongside an extracted GPU zip folder (e.g. `FullTrack100-v7` or `FullTrack100-v8`), `run.bat` automatically reuses that folder's `.venv-gpu` (installing only any missing lightweight API packages while keeping PyTorch/CUDA untouched) and auto-finds `calibration.tflite` in `models\` if `downloads\` is absent.
