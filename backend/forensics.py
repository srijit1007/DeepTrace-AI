import base64, io
import cv2
import numpy as np
from PIL import Image

def encode(arr):
    buf=io.BytesIO(); Image.fromarray(arr.astype('uint8')).save(buf,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()

def overlay(rgb, values, palette):
    values=cv2.resize(values.astype('float32'),(rgb.shape[1],rgb.shape[0]))
    values=np.clip(values,0,1)
    color=cv2.cvtColor(cv2.applyColorMap((values*255).astype('uint8'),palette),cv2.COLOR_BGR2RGB)
    return encode(rgb*(1-values[...,None]*.65)+color*values[...,None]*.65)

def maps(image,cam=None):
    rgb=np.asarray(image); gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('float32')/255
    residual=gray-cv2.GaussianBlur(gray,(0,0),1.2)
    noise=np.sqrt(cv2.GaussianBlur(residual**2,(0,0),3))
    light=cv2.GaussianBlur(gray,(0,0),12)
    out={'noise':overlay(rgb,noise/(np.percentile(noise,99)+1e-6),cv2.COLORMAP_MAGMA), 'lighting':overlay(rgb,light,cv2.COLORMAP_OCEAN)}
    if cam is not None: out['artifacts']=overlay(rgb,cam,cv2.COLORMAP_JET)
    return out
