## Food Nutrition AI

This project mimics a real-world nutrition tracking scenario where:
- users upload a meal photo
- the system estimates nutritional values
- and provides dietary insights

Dataset
- mmathys/food-nutrients
- Each sample contains:
    - a food image
    - ingredient-level nutrition
    - total nutrition values per plate

This project has two parts. One is about model traning part. Another is about the Web UI design and implementation, i.e., the backend part.


### Project Architecture
```text
food_nutrition_ai/
├── app/
│   └── streamlit_app.py             # App entrance
├── data/
│   └── food_nutrients/
│       ├── images/                  # images data
│       └── nutrition_labels.csv     # contain the image id, total calories, fact, carbohydrate and protein.
├── models/
│   ├── best_model.pth               # Saved model
│   └── target_scaler.pkl            # Saved data preprocessor model (optional)
├── src/
│   ├── dataset.py            
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── genai.py
├── notebooks/
│   └── model_training.ipynb          # EDA, building and trainning model, and metrics visualization.
├── requirements.txt
└── README.md

```

### Model Choice & Training Strategy
This is a multi-output regression problem:

Image → [Calories, Fat, Carbs, Protein]

**Model**
- EfficientNet-B0
    - lightweight
    - pretrained on ImageNet
    - good trade-off between accuracy and speed

**Training Strategy**
- Replace classification head with a 4-d regression head
- Loss function: L1 Loss (MAE)
- Optimizer: AdamW
- Fine-tune all layers

**Training Loop (What Happens Each Epoch)**

During training, for each epoch:
1. Forward pass on training data
2. Compute MAE loss
3. Backpropagation & weight update
4. Evaluate on validation set
5. Save model if validation MAE improves

**Evaluation Metrics (Simple & Practical)**

We use three lightweight metrics:

1. MAE - Average absolute error for each nutrient:
    - Calories MAE
    - Fat MAE
    - Carbs MAE
    - Protein MAE

2. RMSE (Calories only)

    Penalizes large calorie prediction errors.

3. Calories Accuracy@50

    Percentage of samples where: abs(predicted calories − true calories) < 50 kcal.

    This reflects real-world usability.

**Example Evaluation Output**
```text
Validation Metrics:
- MAE Calories: 42.3 kcal
- MAE Fat: 3.1 g
- MAE Carbs: 5.6 g
- MAE Protein: 4.2 g
- Calories Accuracy@50: 72%
```

### Backend Logic Flow

```text
User uploads image
    ↓
Load Vision Model (EfficientNet)
    ↓
Predict food nutritional values
    ↓
Generate explanations using Genai ("google/flan-t5-small") and rules
    ↓
Display UI: labels + nutrition + explanation
```

### Setup
1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd <project-folder-name>
   ```

2. Create a virtual environment named <venvName> (Recommended Python version==3.10.0 or 3.11.0):
   ```bash
   python -m venv <venvName>  # Replace <venvName> by your venv name 
   ```

3. Activate the virtual environment <venvName>:
   ```bash
   # Replace <venvName> by your venv name 

   # Windows (CMD/Powershell)
   <venvName>\Scripts\activate

   # Windows (git bash)
   source <venvName>/Scripts/activate

   # macOS/Linux
   source <venvName>/bin/activate

   # if you wanna quit the current virtual environment
   deactivate
   ```

4. Install the dependencies (Recommended Python version==3.10.0 or 3.11.0):
   ```bash
   pip install -r requirements.txt
   ```

5. Prepare data:
   ```bash
   # Run below command to get the whole images data.
   git clone https://huggingface.co/datasets/mmathys/food-nutrients
   ```
   Place images in `data/food_nutrients/images/`.

   Move CSV `nutrition_labels.csv` in `data/food_nutrients/`.

6. Train: (Recommend run notebooks\model_training.ipynb under GPU)
   ```bash    
   python -m src.train
   ```

7. Run UI:
   ```bash 
   streamlit run app/streamlit_app.py
   ```


**Limitations & Future Work**

**Current Limitations**

1. Limited Dataset Size and Diversity

    The primary limitation of this project lies in the size and diversity of the training dataset. Although a pretrained EfficientNet-B0 model was used, the fine-tuning dataset remains relatively small and does not fully capture the wide variability of real-world food presentations, such as different cooking styles, lighting conditions, portion sizes, and ingredient combinations.
2. Nutrition Labels Are Approximations

    The nutritional values used in this project are derived from dataset-level annotations and ingredient-based estimates rather than laboratory-measured ground truth. In real-world scenarios, the same dish may have substantially different nutritional values depending on preparation method, ingredient proportions, and portion size.

    Therefore, the predicted nutritional values should be interpreted as approximate estimates rather than precise measurements.

3. Single-image, Single-dish Assumption

    The current system assumes that each input image contains a single dish and predicts nutrition values accordingly. This assumption limits the model’s applicability to real-world meals, which often include multiple food items in a single image.

    Additionally, the model does not explicitly estimate portion size, which is a key factor in accurate nutritional analysis.

4. Lightweight Generative Model Constraints

    For the generative explanation component, a lightweight open-source language model was selected to optimise inference speed and resource usage. While this enables efficient deployment, it limits the richness and consistency of the generated explanations, which may sometimes be concise or repetitive.

**Future Improvements**

- Multi-food detection (YOLO + regression)
- Portion size estimation
- Personalized dietary recommendations

