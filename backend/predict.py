import argparse
from PIL import Image
from detector import predict
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('image'); args=parser.parse_args()
    with Image.open(args.image) as image: p,_=predict(image)
    print(f'{"FAKE" if p>.5 else "REAL"} | fake score: {p:.2%} | predicted class score: {max(p,1-p):.2%}')
