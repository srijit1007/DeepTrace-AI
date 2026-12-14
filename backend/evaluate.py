import argparse,json
from pathlib import Path
from PIL import Image
from detector import predict

def main():
    parser=argparse.ArgumentParser();parser.add_argument('dataset');args=parser.parse_args()
    tp=tn=fp=fn=0
    for label in ('real','fake'):
        for path in Path(args.dataset,label).rglob('*'):
            if path.suffix.lower() not in ('.jpg','.jpeg','.png','.webp'):continue
            with Image.open(path) as im: p,_=predict(im)
            actual=label=='fake'; predicted=p>.5
            tp+=int(actual and predicted);tn+=int(not actual and not predicted);fp+=int(not actual and predicted);fn+=int(actual and not predicted)
    n=tp+tn+fp+fn
    if not n: raise SystemExit('No images found')
    print(json.dumps(dict(samples=n,accuracy=(tp+tn)/n,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn),tp=tp,tn=tn,fp=fp,fn=fn),indent=2))
if __name__=='__main__':main()
