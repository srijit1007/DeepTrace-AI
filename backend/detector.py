from pathlib import Path
from functools import lru_cache
import os
import torch
import numpy as np
import cv2
from model import DeepFakeModel

@lru_cache(maxsize=1)
def load_model():
    path=Path(os.getenv('MODEL_PATH','models/model.pth'))
    if not path.is_absolute(): path=Path(__file__).parent/path
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=DeepFakeModel(pretrained=False)
    state=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    return model.to(device).eval(),device

def predict(image):
    model,device=load_model()
    # Equivalent to original validation transform: OpenCV linear resize, ImageNet normalization.
    rgb=cv2.resize(np.asarray(image.convert('RGB')),(224,224),interpolation=cv2.INTER_LINEAR)
    x=(rgb.astype(np.float32)/255-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    x=torch.from_numpy(x.transpose(2,0,1).copy()).unsqueeze(0).to(device)
    with torch.enable_grad():
        features=model.backbone.forward_features(x)
        logits=model.classifier(model.backbone.forward_head(features)).reshape(-1)
        prob=torch.sigmoid(logits[0]).item()
        score=logits[0] if prob>.5 else -logits[0]
        grad=torch.autograd.grad(score,features)[0]
        cam=(grad.mean((2,3),keepdim=True)*features).sum(1).relu()[0].detach().cpu().numpy()
    return prob,cam/(cam.max()+1e-8)
