import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import pandas as pd
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.dataset import LocalFoodDataset, get_transforms
from src.model import build_efficientnet_b0, unfreeze_last_blocks
from src.evaluate import evaluate

TARGET_COLS = ["calories", "fat", "carbohydrates", "protein"]

class WeightedNutritionLoss(nn.Module):
    def __init__(self, w_cal=0.3):
        super().__init__()
        self.mae = nn.L1Loss()
        self.w_cal = w_cal

    def forward(self, preds, targets):
        loss_cal = self.mae(preds[:, 0], targets[:, 0])
        loss_others = self.mae(preds[:, 1:], targets[:, 1:])
        return self.w_cal * loss_cal + loss_others

def scale_targets(train_loader, output_dir):
    """
    Fit StandardScaler on training targets and save it.
    """
    print("[INFO] Scaling training targets...")

    train_targets = []
    for _, targets, _ in train_loader:
        train_targets.append(targets.numpy())

    train_targets = np.vstack(train_targets)
    scaler = StandardScaler().fit(train_targets)

    save_path = os.path.join(output_dir, "target_scaler.pkl")
    joblib.dump(scaler, save_path)
    print("[INFO] Target scaler saved to", save_path)

    return scaler


def train_one_epoch( model, train_loader, optimizer, criterion, scaler, device, epoch):
    model.train()
    train_losses = []

    pbar = tqdm(train_loader, desc=f"Epoch {epoch} train")
    for imgs, targets, _ in pbar:
        imgs = imgs.to(device)
        targets = targets.to(device)

        if scaler is not None:
            t_np = scaler.transform(targets.cpu().numpy())
            targets_scaled = torch.tensor(t_np, dtype=torch.float32, device=device)
        else:
            targets_scaled = targets

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, targets_scaled)
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())
        pbar.set_postfix(train_loss=np.mean(train_losses))

    return float(np.mean(train_losses))


# Normal training
def train(
    csv_path="data/food_nutrients/nutrition_labels.csv",
    images_dir="data/food_nutrients/images",
    output_dir="data/food_nutrients/models",
    epochs=8,
    batch_size=16,
    lr=3e-4,
    image_size=224,
    device="cuda" if torch.cuda.is_available() else "cpu",
    criterion=nn.L1Loss(),
    scaler_flg=False
):
    # -------- Data --------
    df = pd.read_csv(csv_path)
    # Remove one outlier
    df = df[df["total_calories"] < 1500]

    indices = np.arange(len(df))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42)

    train_ds = LocalFoodDataset(
        csv_path, images_dir,
        transform=get_transforms(image_size, train=True),
        indices=train_idx
    )
    val_ds = LocalFoodDataset(
        csv_path, images_dir,
        transform=get_transforms(image_size, train=False),
        indices=val_idx
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # -------- Model --------
    model = build_efficientnet_b0(num_outputs=len(TARGET_COLS), pretrained=True, device=device, freeze_backbone=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # -------- Scaler --------
    scaler = scale_targets(train_loader, output_dir) if scaler_flg else None

    # -------- History --------
    history = {
        "train_loss": [],
        "val_loss": [],
        "mae_calories": [],
        "mae_fat": [],
        "mae_carbs": [],
        "mae_protein": [],
        "rmse_calories": [],
        "calorie_acc_50": [],
        "Training time": None
    }

    best_val_mae = float("inf")

    start = time.time()
    # -------- Training loop --------
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device, epoch)
        metrics = evaluate(model, val_loader, criterion, scaler, device)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={metrics['val_loss']:.4f}"
        )

        # update history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(metrics["val_loss"])
        history["mae_calories"].append(metrics["mae_calories"])
        history["mae_fat"].append(metrics["mae_fat"])
        history["mae_carbs"].append(metrics["mae_carbs"])
        history["mae_protein"].append(metrics["mae_protein"])
        history["rmse_calories"].append(metrics["rmse_calories"])
        history["calorie_acc_50"].append(metrics["calorie_acc_50"])

        # save best model
        if metrics["val_loss"] < best_val_mae:
            best_val_mae = metrics["val_loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict()
                },
                os.path.join(output_dir, "best_model_cri.pth")
            )
            print("[INFO] Best model saved.")

    duration = time.time() - start
    history["Training time"] = duration
    print("[INFO] Training finished. Best val MAE:", best_val_mae)
    return history


# Contain fine-tuned operation.
def train_with_partial_unfreeze(
    csv_path="data/food_nutrients/nutrition_labels.csv",
    images_dir="data/food_nutrients/images",
    output_dir="data/food_nutrients/models",
    stage1_epochs=6,
    stage2_epochs=10,
    batch_size=16,
    lr=3e-4,
    image_size=224,
    device="cuda" if torch.cuda.is_available() else "cpu",
    criterion=nn.L1Loss(),
    scaler_flg=False
):
    # -------- Data --------
    df = pd.read_csv(csv_path)
    # Remove one outlier
    df = df[df["total_calories"] < 1500]
    print("[INFO] Total images:", len(df))
    
    indices = np.arange(len(df))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42)

    train_ds = LocalFoodDataset(
        csv_path, images_dir,
        transform=get_transforms(image_size, train=True),
        indices=train_idx
    )
    val_ds = LocalFoodDataset(
        csv_path, images_dir,
        transform=get_transforms(image_size, train=False),
        indices=val_idx
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # -------- Model --------
    model = build_efficientnet_b0(num_outputs=len(TARGET_COLS), pretrained=True, device=device, freeze_backbone=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # -------- Scaler --------
    scaler = scale_targets(train_loader, output_dir) if scaler_flg else None

    # -------- History initialization--------
    history = {k: [] for k in [
        "train_loss", "val_loss",
        "mae_calories", "rmse_calories", "calorie_acc_50",
        "mae_fat", "mae_carbs", "mae_protein"
    ]}

    best_val_mae = float("inf")
    start = time.time()
    # -------- Stage 1 training --------
    # -------- Training loop --------
    print("\n[INFO] Stage 1: Train regression head only\n")
    for epoch in range(1, stage1_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device, epoch)
        metrics = evaluate(model, val_loader, criterion, scaler, device)

        print(
            f"Epoch {epoch}/{stage1_epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={metrics['val_loss']:.4f}"
        )

        # update history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(metrics["val_loss"])
        history["mae_calories"].append(metrics["mae_calories"])
        history["mae_fat"].append(metrics["mae_fat"])
        history["mae_carbs"].append(metrics["mae_carbs"])
        history["mae_protein"].append(metrics["mae_protein"])
        history["rmse_calories"].append(metrics["rmse_calories"])
        history["calorie_acc_50"].append(metrics["calorie_acc_50"])

    # -------- Stage 2: partial unfreeze --------
    print("\n[INFO] Stage 2: Fine-tune last backbone blocks\n")
    unfreeze_last_blocks(model, n_blocks=2)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features[-2:].parameters(), "lr": 1e-4},
            {"params": model.classifier.parameters(), "lr": 3e-4},
        ],
        weight_decay=1e-4
    )

    for epoch in range(1, stage2_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device, epoch)
        metrics = evaluate(model, val_loader, criterion, scaler, device)

        print(f"[Stage 2][Epoch {epoch}] train_loss={train_loss:.4f} | val_loss={metrics['val_loss']:.4f}")

        # update history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(metrics["val_loss"])
        history["mae_calories"].append(metrics["mae_calories"])
        history["mae_fat"].append(metrics["mae_fat"])
        history["mae_carbs"].append(metrics["mae_carbs"])
        history["mae_protein"].append(metrics["mae_protein"])
        history["rmse_calories"].append(metrics["rmse_calories"])
        history["calorie_acc_50"].append(metrics["calorie_acc_50"])

        # save best model
        if metrics["val_loss"] < best_val_mae:
            best_val_mae = metrics["val_loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict()
                },
                os.path.join(output_dir, "best_model_freeze_col_4.pth")
            )
            print("[INFO] Best model saved.")

    duration = time.time() - start
    history["Training time"] = duration
    print("[INFO] Training finished. Best val MAE:", best_val_mae)
    return history


if __name__ == "__main__":
    train()
