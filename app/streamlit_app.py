import sys
import os
import io
import time
import json
from datetime import datetime
import streamlit as st
from PIL import Image
import pandas as pd
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.predict import load_model, predict_image
from src.genai import generate_explanation

MODEL_PATH = "models/best_model_eff.pth"
# --------- Config ----------
st.set_page_config(page_title="Automated Nutritional Analysis App", layout="centered")
st.title("Automated Nutritional Analysis App")
st.caption("EfficientNet-B0 · Option to correct	· Personalised Nutrition")

device = "cuda" if torch.cuda.is_available() else "cpu"

# --------- Initialize model (cached) ----------
@st.cache_resource
def init_model():
    model, scaler = load_model(checkpoint_path=MODEL_PATH, device=device)
    return model, scaler

model, scaler = init_model()

# --------- User profile ----------
st.sidebar.header("User Profile (optional)")
goal = st.sidebar.selectbox("Dietary goal", ["Balanced diet", "Weight loss", "Muscle gain"])
daily_cal_limit = st.sidebar.number_input("Daily calorie target  (kcal)", min_value=0, value=2000, step=50)

# --------- Upload section ----------
st.subheader("Upload Meal Image")
uploaded = st.file_uploader("Upload a meal photo", type=["jpg", "jpeg", "png"])
dish_input = st.text_input("Detected / input dish name (optional)", value="")

# --------- Predict button ----------
if uploaded is not None:
    try:
        img = Image.open(uploaded).convert("RGB")
    except Exception:
        st.error("Cannot read the uploaded image. Please try another file.")
        img = None

    if img is not None:
        st.image(img, caption="Uploaded image", width=400)

        if st.button("Predict nutrition"):
            with st.spinner("Running model..."):
                # preds is a dict with keys: calories, fat, carbohydrates, protein
                preds = predict_image(img, model, scaler, device=device)
                preds["calories"] = 8*preds["fat"] + 4*preds["carbohydrates"] + 4*preds["protein"]
            # store preds in session for further actions
            st.session_state["preds"] = preds
            # also store the uploaded filename in session (if any)
            st.session_state["uploaded_filename"] = getattr(uploaded, "name", f"upload_{int(time.time())}.png")
            st.success("Prediction completed.")

# --------- Display prediction & allow correction ----------
if "preds" in st.session_state:
    preds = st.session_state["preds"]

    # convert to int for display
    preds_int = {
        "Calories": int(round(preds["calories"])),
        "Fat": int(round(preds["fat"])),
        "Carbs": int(round(preds["carbohydrates"])),
        "Protein": int(round(preds["protein"]))
    }

    st.subheader("Predicted nutrition (per serving)")
    col1, col2 = st.columns(2)
    col1.metric("Calories (kcal)", preds_int["Calories"])
    col1.metric("Fat (g)", preds_int["Fat"])
    col2.metric("Carbs (g)", preds_int["Carbs"])
    col2.metric("Protein (g)", preds_int["Protein"])
    
 # ---------------- Human-in-the-loop correction ----------------
    st.subheader("Correct values if needed")

    c1, c2, c3, c4 = st.columns(4)
    corrected = {}
    corrected["calories"] = c1.number_input("Calories (kcal)", value=preds_int["Calories"], step=1)
    corrected["fat"] = c2.number_input("Fat (g)", value=preds_int["Fat"], step=1)
    corrected["carbohydrates"] = c3.number_input("Carbs (g)", value=preds_int["Carbs"], step=1)
    corrected["protein"] = c4.number_input("Protein (g)", value=preds_int["Protein"], step=1)

    corrected_dish = st.text_input("Correct dish name (optional)", value=dish_input.strip())

    if st.button("Use corrected values"):
        st.session_state["final_nutrition"] = corrected
        st.session_state["final_dish"] = (corrected_dish if corrected_dish else "This dish")
        st.success("Corrected values applied.")

# --------- Personalised recommendation + GenAI explanation ----------
if "final_nutrition" in st.session_state:
    final = st.session_state["final_nutrition"]
    dish_name = st.session_state["final_dish"]

    st.subheader("Personalised recommendation")
    # simple rule-based advice
    if goal == "Weight loss" and (final["calories"] > 800 or final["calories"] > (daily_cal_limit*(2/5))):
        st.info("This meal is relatively high in calories. Consider reducing portion size.")
    elif goal == "Muscle gain" and final["protein"] < 25:
        st.info("Protein content is low for muscle gain. Consider adding lean protein.")
    elif goal == "Balanced diet" and final["calories"] > (daily_cal_limit*(2/5)):
        st.info("This meal is relatively high in calories. Consider reducing portion size.")
    else:
        st.info("This meal is generally suitable for your selected goal.")

    # GenAI explanation
    with st.spinner("Generating AI explanation..."):
        explanation = generate_explanation(
            dish_name=dish_name,
            nutrition_dict=final,
            user_goal=goal,
            daily_target=daily_cal_limit,
            max_length=460
        )

    st.subheader("AI explanation")
    st.write(explanation)

# Footer
st.markdown("---")
st.caption(
    "This app demonstrates an AI-assisted nutritional analysis system with human correction and personalised recommendations."
)
