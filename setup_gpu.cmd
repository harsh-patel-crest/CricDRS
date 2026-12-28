@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "GPU_PY=.venv-gpu\Scripts\python.exe"
if exist "%GPU_PY%" goto install
py -3.12 -m venv .venv-gpu
if not errorlevel 1 goto install
python -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" || goto needpython
python -m venv .venv-gpu || exit /b 1
:install
"%GPU_PY%" -m pip install --upgrade pip || exit /b 1
"%GPU_PY%" -m pip install torch==2.9.1+cu126 torchvision==0.24.1+cu126 --index-url https://download.pytorch.org/whl/cu126 || exit /b 1
"%GPU_PY%" -m pip install -r requirements.txt || exit /b 1
"%GPU_PY%" -m pip check || exit /b 1
"%GPU_PY%" -c "import torch, numpy as np; from drs_core.inference import InferenceDevice; from drs_core.perception import TwoPassBallPerception; d=InferenceDevice('cuda:0'); print(torch.__version__,d.report['gpu']); p=TwoPassBallPerception('downloads/best.pt','downloads/yolov8n-pose.pt',runtime=d); frame=np.zeros((1280,720,3),dtype=np.uint8); p.ball_model.predict(frame,imgsz=960,verbose=False); p.pose_model.predict(frame,imgsz=320,verbose=False); torch.cuda.synchronize()" || exit /b 1
echo GPU checks passed. Run .venv-gpu\Scripts\python.exe run_auto.py "path\to\delivery.mp4" --device cuda:0
exit /b 0
:needpython
echo Install 64-bit Python 3.12 with the Windows Python launcher, then run setup_gpu.cmd again.
exit /b 1
