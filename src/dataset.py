import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import pandas as pd
import numpy as np

TARGET_COLS = ["total_calories", "total_fat", "total_carb", "total_protein"]

def get_transforms(image_size=224, train=True):
    if train:
        return T.Compose([
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
            T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ])
    else:
        return T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ])

class LocalFoodDataset(Dataset):
    """
    Dataset reading images from folder and CSV with nutrition labels.
    CSV must contain columns: id, file_name, calories, fat, carbohydrates, protein
    """
    def __init__(self, csv_path, images_dir, transform=None, target_cols=TARGET_COLS, indices=None):
        self.df = pd.read_csv(csv_path)
        if indices is not None:
            self.df = self.df.iloc[indices].reset_index(drop=True)
        self.images_dir = images_dir
        self.transform = transform
        self.target_cols = target_cols

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.images_dir, row["file_name"])
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")

        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        # Targets to float32
        targets = []
        for c in self.target_cols:
            val = row.get(c, 0.0)
            # handle missing
            if pd.isna(val):
                val = 0.0
            targets.append(float(val))
        targets = torch.tensor(targets, dtype=torch.float32)
        meta = {"file_name": row.get("file_name", None), "id": row.get("id", None)}
        return img, targets, meta
