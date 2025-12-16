from transformers import pipeline
import torch
from functools import lru_cache

# Default small model (fits Colab / local)
GEN_MODEL = "google/flan-t5-small"

# Cache the pipeline to avoid recreating it repeatedly (This process is expensive.)
@lru_cache(maxsize=1)
def get_generator(model_name=GEN_MODEL):
    """
    Returns a cached text2text-generation pipeline.
    device: 0 for GPU, -1 for CPU
    """
    device = 0 if torch.cuda.is_available() else -1
    return pipeline("text2text-generation", model=model_name, device=device)

# Prompt template enhanced to accept user goal and daily calorie target
PROMPT = """You are a helpful nutrition assistant.

Dish: {dish}

Nutrition per serving:
- Calories: {calories:.0f} kcal
- Fat: {fat:.0f} g
- Carbs: {carbohydrates:.0f} g
- Protein: {protein:.0f} g

Respond in EXACTLY the following format:

Explanation:
<one sentence>

Health Tip:
<one short actionable tip>

Serving Suggestion:
<one short suggestion>
"""


def generate_explanation(dish_name, nutrition_dict, model_name=GEN_MODEL, user_goal="Balanced diet", daily_target=None, max_length=320):
    """
    Generate a short explanation & suggestion using a text2text model.

    Args:
        dish_name (str): the dish name (human provided or input)
        nutrition_dict (dict): keys must include calories, fat, carbohydrates, protein (numeric)
        model_name (str): model id on HuggingFace
        user_goal (str): e.g. "Weight loss", "Muscle gain", "Balanced diet"
        daily_target (float or None): user's daily calorie target (optional)
        max_length (int): generation max length

    Returns:
        str: generated text
    """
    gen = get_generator(model_name)
    # Ensure keys exist
    keys_needed = ["calories", "fat", "carbohydrates", "protein"]
    safe = {k: float(nutrition_dict.get(k, 0.0)) for k in keys_needed}

    # Format daily target
    dt_str = f"{daily_target:.0f} kcal" if (daily_target is not None and daily_target > 0) else "N/A"

    prompt = PROMPT.format(
        goal=user_goal,
        daily_target=dt_str,
        dish=dish_name,
        calories=safe["calories"],
        fat=safe["fat"],
        carbohydrates=safe["carbohydrates"],
        protein=safe["protein"],
    )

    out = gen(prompt, max_length=max_length, do_sample=False)
    # pipeline returns a list of dicts with 'generated_text'
    return out[0].get("generated_text", "").strip()
