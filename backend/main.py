import os, io, json
from pathlib import Path
from threading import Lock
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, ExifTags
from detector import predict, load_model
from forensics import maps
from face_detection import analyze_faces
from gemini_review import review
load_dotenv(Path(__file__).with_name('.env'))
app=FastAPI(title='DeepTrace')
lock=Lock()
Image.MAX_IMAGE_PIXELS=25_000_000

@app.get('/api/health')
def health():
    try:
        with lock: _,device=load_model()
        return {'ok':True,'modelReady':True,'device':str(device),'geminiConfigured':bool(os.getenv('GEMINI_API_KEY'))}
    except Exception as e:
        return {'ok':True,'modelReady':False,'error':str(e)[:400]}

@app.post('/api/analyze')
def analyze(file:UploadFile=File(...), explain:bool=Form(False)):
    raw=file.file.read(10*1024*1024+1)
    if len(raw)>10*1024*1024: raise HTTPException(413,'Maximum file size is 10 MB')
    try:
        with Image.open(io.BytesIO(raw)) as src:
            if src.format not in ('JPEG','PNG','WEBP'): raise ValueError('Unsupported format')
            if src.width*src.height>25_000_000: raise ValueError('Image too large')
            exif=src.getexif(); metadata={'format':src.format,'resolution':f'{src.width} × {src.height}','camera':str(exif.get(272,'Unknown')),'bytes':len(raw)}
            image=ImageOps.exif_transpose(src).convert('RGB'); image.load()
    except Exception: raise HTTPException(400,'Invalid or unsupported image (JPEG, PNG, WebP only)')
    warnings=[]; probability=None; cam=None
    try:
        with lock: probability,cam=predict(image)
    except Exception as e: warnings.append(f'Model unavailable: {type(e).__name__}: {str(e)[:400]}')
    face_detection={'status':'unavailable','count':None,'faces':[],'annotatedImage':None}
    try:
        with lock: face_detection=analyze_faces(image,predict)
        if face_detection['status']=='no_face': warnings.append('No face detected by MTCNN; full-image analysis retained.')
        if face_detection['count']>face_detection['maxAnalyzed']: warnings.append('Only the five highest-confidence faces were classified.')
    except Exception as e:
        warnings.append(f'MTCNN unavailable ({type(e).__name__}); full-image analysis retained.')
    image.thumbnail((1200,1200))
    reasoning='Local image maps are descriptive, not proof of manipulation.'
    heatmaps=maps(image,cam)
    gemini=review(image,probability,face_detection,heatmaps) if explain else {'status':'not_requested'}
    if gemini.get('message'): warnings.append(gemini['message'])
    return {'fakeProbability':probability,'confidence':None if probability is None else max(probability,1-probability),'verdict':'Model unavailable' if probability is None else ('Likely manipulated' if probability>.5 else 'Likely real'),'metadata':metadata,'reasoning':reasoning,'heatmaps':heatmaps,'geminiReview':gemini,'warnings':warnings,'faceDetection':face_detection}

static=Path(__file__).parent.parent/'frontend'/'dist'
if static.exists(): app.mount('/',StaticFiles(directory=static,html=True),name='frontend')
