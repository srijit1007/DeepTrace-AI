import albumentations as A
from albumentations.pytorch import ToTensorV2

# Training transformations (with augmentation)
def get_train_transforms(image_size=224):
    return A.Compose([
        A.Resize(image_size, image_size),

        A.HorizontalFlip(p=0.5),

        A.RandomBrightnessContrast(p=0.3),

        A.GaussNoise(p=0.2),

        A.CoarseDropout(
            num_holes_range=(1, 8),
            hole_height_range=(1, 16),
            hole_width_range=(1, 16),
            p=0.2
        ),

        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),

        ToTensorV2()
    ])


# Validation transformations (NO augmentation)
def get_val_transforms(image_size=224):
    return A.Compose([
        A.Resize(image_size, image_size),

        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),

        ToTensorV2()
    ])