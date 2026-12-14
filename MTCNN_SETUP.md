# MTCNN upgrade
Copy the backend and frontend folders over your existing project, preserving models/model.pth, .env and your environments. Stop both servers first.

In your existing activated backend virtual environment run:

    python -m pip install --no-deps facenet-pytorch==2.6.0
    python -c "from facenet_pytorch import MTCNN; print('MTCNN import OK')"
    python -m uvicorn main:app --host 127.0.0.1 --port 8000

The no-deps install avoids downgrading your existing PyTorch, torchvision, NumPy and Pillow. facenet-pytorch 2.6.0 declares older dependency ranges, so compatibility with your installed versions must be tested. If import fails, send the traceback; do not blindly downgrade torch. Existing timm setup normally includes torchvision. Install requests and tqdm if missing.

Frontend: npm run dev -- --port 5175 --strictPort

Test single face, multiple faces and no face. The original prediction remains unchanged; up to five faces receive separate experimental crop predictions and crop-local Grad-CAM. Detection uses a 1200px preview, threshold .90. Coordinates are in the EXIF-oriented original image, including crop margin. The existing Gemini option is unchanged. No new model training is performed.
