import numpy as np
import torch


def evaluate(model, val_loader, criterion, scaler, device):
    model.eval()

    val_losses = []
    preds_list = []
    targets_list = []

    with torch.no_grad():
        for imgs, targets, _ in val_loader:
            imgs = imgs.to(device)
            targets = targets.to(device)

            if scaler is not None:
                t_np = scaler.transform(targets.cpu().numpy())
                targets_scaled = torch.tensor(t_np, dtype=torch.float32, device=device)
            else:
                targets_scaled = targets

            outputs = model(imgs)
            loss = criterion(outputs, targets_scaled)
            val_losses.append(loss.item())

            out_np = outputs.cpu().numpy()
            if scaler is not None:
                out_np = scaler.inverse_transform(out_np)

            preds_list.append(out_np)
            targets_list.append(targets.cpu().numpy())

    preds = np.vstack(preds_list)
    targets = np.vstack(targets_list)

    # ------- Metrics (original scale) -------
    abs_err = np.abs(preds - targets)

    mae = abs_err.mean(axis=0)
    rmse = np.sqrt(((preds - targets) ** 2).mean(axis=0))

    # Calories tolerance accuracy (±50 kcal)
    cal_err = abs_err[:, 0]
    calorie_acc_50 = float(np.mean(cal_err < 50))

    metrics = {
        "val_loss": float(np.mean(val_losses)),   # for training monitoring
        "mae_calories": float(mae[0]),
        "mae_fat": float(mae[1]),
        "mae_carbs": float(mae[2]),
        "mae_protein": float(mae[3]),
        "rmse_calories": float(rmse[0]),
        "calorie_acc_50": calorie_acc_50
    }

    return metrics
