import os
from PIL import Image
from facenet_pytorch import MTCNN
from tqdm import tqdm
import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'


mtcnn = MTCNN(image_size=224, margin=20, post_process=False, device=device)


INPUT_DIR = "data/raw"
OUTPUT_DIR = "data/processed"

def process_images(label):
    input_path = os.path.join(INPUT_DIR, label)
    output_path = os.path.join(OUTPUT_DIR, label)

    os.makedirs(output_path, exist_ok=True)

    if not os.path.exists(input_path):
        print(f"❌ Folder not found: {input_path}")
        return

    images = os.listdir(input_path)

    for img_name in tqdm(images, desc=f"Processing {label}"):

        img_path = os.path.join(input_path, img_name)

        try:
            
            if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            
            img = Image.open(img_path).convert("RGB")

            
            face = mtcnn(img)

            if face is not None:
                
                face = face.permute(1, 2, 0).cpu().numpy()
                face = face.clip(0, 255).astype("uint8")
                face = Image.fromarray(face)
            else:
            
                face = img.resize((224, 224))

            
            save_path = os.path.join(output_path, img_name)
            face.save(save_path)

        except Exception as e:
            print(f"⚠️ Error processing {img_name}: {e}")

def main():
    print("🚀 Starting preprocessing...")

    process_images("real")
    process_images("fake")

    print("✅ Preprocessing completed!")

if __name__ == "__main__":
    main()