"""Runtime MTCNN detection; original image scores remain authoritative."""
from functools import lru_cache
import math
import numpy as np
import cv2
from PIL import Image, ImageDraw
from forensics import encode, overlay

@lru_cache(maxsize=1)
def load_mtcnn():
    import torch
    from facenet_pytorch import MTCNN
    return MTCNN(keep_all=True, post_process=False, device='cuda' if torch.cuda.is_available() else 'cpu').eval()

def analyze_faces(image, predict, max_faces=5):
    preview = image.copy()
    preview.thumbnail((1200, 1200))
    boxes, probs = load_mtcnn().detect(preview)
    candidates = []
    if boxes is not None:
        for box, prob in zip(boxes, probs):
            box = np.asarray(box, dtype=np.float64)
            prob = float(prob)

            if not np.isfinite(box).all() or not np.isfinite(prob) or prob < .90:
                continue
            x1, y1, x2, y2 = map(float, box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(preview.width, x2), min(preview.height, y2)
            if x2 > x1 and y2 > y1:
                candidates.append((x1, y1, x2, y2, prob))
    candidates.sort(key=lambda b:b[4], reverse=True)
    annotated=preview.copy(); draw=ImageDraw.Draw(annotated)
    faces=[]
    for i,(x1,y1,x2,y2,p) in enumerate(candidates):
        draw.rectangle((x1,y1,x2,y2),outline='#63e6c5',width=3)
        draw.text((x1,max(0,y1-13)),str(i+1),fill='#63e6c5')
        if i>=max_faces: continue
        sx,sy=image.width/preview.width,image.height/preview.height
        # Add context around the detected face, clipped to the original image.
        mx,my=(x2-x1)*.05,(y2-y1)*.05
        crop_box=(max(0,math.floor((x1-mx)*sx)),max(0,math.floor((y1-my)*sy)),min(image.width,math.ceil((x2+mx)*sx)),min(image.height,math.ceil((y2+my)*sy)))
        crop=image.crop(crop_box); crop.thumbnail((512,512))
        face={'id':i+1,'box':list(crop_box),'detectionConfidence':p,'preview':encode(np.asarray(crop)),'fakeProbability':None,'gradCam':None}
        try:
            score,cam=predict(crop)
            face.update(fakeProbability=score,gradCam=overlay(np.asarray(crop),cam,cv2.COLORMAP_JET))
        except Exception as exc:
            face['warning']=f'Face prediction unavailable ({type(exc).__name__})'
        faces.append(face)
    return {'status':'ok' if candidates else 'no_face','count':len(candidates),'faces':faces,'annotatedImage':encode(np.asarray(annotated)),'maxAnalyzed':max_faces}
