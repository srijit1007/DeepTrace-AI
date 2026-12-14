# DeepTrace — your trained model edition

Includes your original 72 MB checkpoint and custom EfficientNet-B4 classifier. No retraining or paid API needed. Python 3.11 and Node.js 20+ recommended.

## Windows setup
Extract ZIP and open the DeepTraceComplete folder (the one containing backend and frontend). In PowerShell:

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Visit http://127.0.0.1:8000/api/health and verify modelReady is true. The included weights are loaded strictly, without downloading pretrained weights. In another terminal, from project root:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. Upload JPEG, PNG or WebP (10 MB max). Download JSON and PNG maps from the dashboard. For Gemini, optionally set GEMINI_API_KEY in backend/.env and restart backend; check the opt-in checkbox. Images are sent to Google only when requested. Free tier availability depends on account and quotas. No key is required otherwise.

## Model details
Original classifier: EfficientNet-B4, 1792 → 512 → 1, ReLU, dropout 0.3. RGB 224x224 OpenCV linear resize, ImageNet normalization, sigmoid fake score, fake if >0.5. The predicted-class score is max(p,1-p), not calibrated confidence. Grad-CAM uses the predicted class logit (negative logit for real). Noise is local high-frequency residual energy; lighting is smoothed luminance, not direction or manipulation evidence. Whole-image inference matches original predict.py; MTCNN is not applied automatically because training dataset preprocessing is unverified.

## Original training tools
Original scripts are retained with minor fixes. Training still uses original dataset paths; edit train.py before running. Optional face preprocessing requires facenet-pytorch and tqdm in a separate compatible environment; corrected pixel conversion is for future preprocessing, not existing weights. Evaluate on labeled real/fake folders with `python evaluate.py PATH_TO_VAL` from backend. This computes actual metrics, not invented accuracy. `python predict.py PATH_TO_IMAGE` performs CLI inference.

## Verification limitations
Checkpoint was safely loaded and classifier tensor shapes verified. Python syntax and local forensic map generation checked. Full model inference and frontend build could not be tested in the creation environment because dependencies were unavailable. Gemini requires a user key. No validation dataset was provided; accuracy is unknown. Do not treat predictions or maps as proof of authenticity.
