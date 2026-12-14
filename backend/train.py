import os
import glob
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np

from model import DeepFakeModel
from augmentations import get_train_transforms, get_val_transforms

device = 'cuda' if torch.cuda.is_available() else 'cpu'


# Dataset Class
class DeepFakeDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        img = np.array(img)

        if self.transform:
            img = self.transform(image=img)['image']

        label = torch.tensor(self.labels[idx], dtype=torch.float32)

        return img, label


# Load dataset paths (FIXED: supports jpg + png)
def load_data(data_dir):
    real = glob.glob(os.path.join(data_dir, "real", "*.jpg")) + \
           glob.glob(os.path.join(data_dir, "real", "*.png"))

    fake = glob.glob(os.path.join(data_dir, "fake", "*.jpg")) + \
           glob.glob(os.path.join(data_dir, "fake", "*.png"))

    paths = real + fake
    labels = [0]*len(real) + [1]*len(fake)

    print(f"Loaded {len(paths)} images from {data_dir}")

    return paths, labels


def train():
    print("🚀 Training started...")

    train_dir = "D:/deepfake/Data/Dataset/train"
    val_dir = "D:/deepfake/Data/Dataset/val"

    # Load data
    train_paths, train_labels = load_data(train_dir)
    val_paths, val_labels = load_data(val_dir)

    if len(train_paths) == 0:
        print("❌ No training images found!")
        return

    # Transforms
    train_transform = get_train_transforms()
    val_transform = get_val_transforms()

    # Dataset
    train_dataset = DeepFakeDataset(train_paths, train_labels, train_transform)
    val_dataset = DeepFakeDataset(val_paths, val_labels, val_transform)

    # Loader
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8)

    # Model
    model = DeepFakeModel().to(device)

    # Loss + Optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    EPOCHS = 1

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(imgs).reshape(-1)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{EPOCHS} Loss: {total_loss:.4f}")

    # Save model
    torch.save(model.state_dict(), "model.pth")
    print("✅ Model saved as model.pth")


if __name__ == "__main__":
    train()