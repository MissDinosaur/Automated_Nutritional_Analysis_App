import torch.nn as nn
import torch
from torchvision import models

def build_efficientnet_b0(num_outputs=4, pretrained=True, device="cpu", freeze_backbone=False):
    """
    Build EfficientNet-B0 for regression.
    Optionally freeze backbone for stage-1 training.
    """
    try:
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
    except Exception:
        model = models.efficientnet_b0(pretrained=pretrained)

    # Replace classifier
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_outputs)
    )

    # Freeze backbone if required
    if freeze_backbone:
        for p in model.features.parameters():
            p.requires_grad = False

    return model.to(device)


def unfreeze_last_blocks(model, n_blocks=2):
    """
    Unfreeze last n blocks of EfficientNet backbone.
    """
    print(f"[INFO] Unfreezing last {n_blocks} EfficientNet blocks")
    for p in model.features[-n_blocks:].parameters():
        p.requires_grad = True
