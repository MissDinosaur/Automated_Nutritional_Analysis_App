import torch
from PIL import Image
from torchvision import transforms
import numpy as np
import joblib
from src.model import build_efficientnet_b0

TARGET_COLS = ["calories", "fat", "carbohydrates", "protein"]
def load_model(checkpoint_path="models/best_model.pth", device="cpu"):
    ck = torch.load(checkpoint_path, map_location=device)
    model = build_efficientnet_b0(num_outputs=len(TARGET_COLS), pretrained=False, device=device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    scaler = None
    try:
        scaler = joblib.load("models/target_scaler.pkl")
        print("[INFO] Load the Scaler successfully.")
    except Exception:
        scaler = None
    print("[INFO] Load the model successfully.")
    return model, scaler

def preprocess(img, image_size=224):
    if isinstance(img, str):
        img = Image.open(img).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    return transform(img).unsqueeze(0)

def predict_image(img, model, scaler=None, device="cpu"):
    print("[INFO] Preprocess the image data.")
    x = preprocess(img).to(device)
    with torch.no_grad():
        out = model(x).cpu().numpy()
    out = out.squeeze()
    if scaler is not None:
        out = scaler.inverse_transform(out.reshape(1,-1)).squeeze()
    out = np.clip(out, a_min=0, a_max=None)  # no negative nutrition
    print("[INFO] Finish predicting this image.")
    return dict(zip(TARGET_COLS, out.tolist()))
