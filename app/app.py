"""

python app/app.py

"""

from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn as nn


# ============================================================
# Paths and model configuration
# ============================================================

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
MODELS_DIR = PROJECT_ROOT / "models"

WEIGHT_FILES = [
    "best_tuned_cardiovascular_dnn.pth",
    "best_cardiovascular_dnn.pth",
]

DEVICE = torch.device("cpu")
THRESHOLD = 0.50


# ============================================================
# Preprocessing configuration
# Keep this order identical to the training notebook.
# ============================================================

FEATURES = [
    "age",
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
]

CONTINUOUS = ["age", "height", "weight", "ap_hi", "ap_lo"]

SCALER_MEAN = np.array(
    [
        53.26995614533065,
        164.42995864380842,
        74.09856801909308,
        126.66140756800087,
        81.2895115596932,
    ],
    dtype=np.float64,
)

SCALER_SCALE = np.array(
    [
        6.768521268496004,
        7.917206458152147,
        14.253526801950025,
        16.6942929251326,
        9.424226955291301,
    ],
    dtype=np.float64,
)

CONT_IDX = [FEATURES.index(column) for column in CONTINUOUS]

GENDER = {"Female (1)": 1, "Male (2)": 2}
LEVEL = {
    "1 - Normal": 1,
    "2 - Above normal": 2,
    "3 - Well above normal": 3,
}

TRAIN_RANGES = {
    "Age (years)": (29.5, 65.0),
    "Height (cm)": (120, 220),
    "Weight (kg)": (30, 200),
    "Systolic BP": (70, 250),
    "Diastolic BP": (40, 150),
}


# ============================================================
# Model definition
# Must match CardiovascularDNN in the training notebook.
# ============================================================

class CardiovascularDNN(nn.Module):
    def __init__(self, input_dim=11, dropout=0.3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# Load trained model from the project's models/ directory
# ============================================================

def find_weights() -> Path:
    for filename in WEIGHT_FILES:
        path = MODELS_DIR / filename
        if path.is_file():
            return path

    expected = "\n".join(f"  - {MODELS_DIR / name}" for name in WEIGHT_FILES)
    raise FileNotFoundError(
        "Could not find a model checkpoint. Expected one of:\n" + expected
    )


def load_model():
    weights_path = find_weights()

    # weights_only=False is needed for compatibility with checkpoints
    # containing ordinary Python objects in some PyTorch versions.
    try:
        checkpoint = torch.load(
            weights_path,
            map_location=DEVICE,
            weights_only=True,
        )
    except TypeError:
        # Older PyTorch versions do not support weights_only.
        checkpoint = torch.load(weights_path, map_location=DEVICE)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"Unexpected checkpoint format in {weights_path}. "
            "Expected a dictionary containing 'model_state_dict'."
        )

    input_dim = checkpoint.get("input_dim", len(FEATURES))
    dropout = checkpoint.get("dropout", 0.3)

    if input_dim != len(FEATURES):
        raise ValueError(
            f"Checkpoint expects {input_dim} features, but the app supplies "
            f"{len(FEATURES)}."
        )

    loaded_model = CardiovascularDNN(
        input_dim=input_dim,
        dropout=dropout,
    ).to(DEVICE)

    loaded_model.load_state_dict(checkpoint["model_state_dict"])
    loaded_model.eval()

    print(f"Loaded model: {weights_path}")
    print(
        "Trainable parameters:",
        sum(p.numel() for p in loaded_model.parameters() if p.requires_grad),
    )

    return loaded_model


model = load_model()


# ============================================================
# Prediction
# ============================================================

def predict(
    age,
    gender,
    height,
    weight,
    ap_hi,
    ap_lo,
    cholesterol,
    gluc,
    smoke,
    alco,
    active,
):
    numeric_values = {
        "Age (years)": age,
        "Height (cm)": height,
        "Weight (kg)": weight,
        "Systolic BP": ap_hi,
        "Diastolic BP": ap_lo,
    }

    missing = [
        name for name, value in numeric_values.items()
        if value is None
    ]

    if missing:
        raise gr.Error("Please provide: " + ", ".join(missing))

    if height <= 0 or weight <= 0:
        raise gr.Error("Height and weight must be positive numbers.")

    if ap_hi <= ap_lo:
        raise gr.Error(
            f"Invalid blood pressure: systolic pressure ({ap_hi:g}) "
            f"must be greater than diastolic pressure ({ap_lo:g})."
        )

    outside = [
        name
        for name, (lower, upper) in TRAIN_RANGES.items()
        if not lower <= numeric_values[name] <= upper
    ]

    warning = None
    if outside:
        warning = (
            "Input outside the dataset's training range for: "
            + ", ".join(outside)
            + ". The prediction may be less reliable."
        )

    # Preserve the exact feature order used during training.
    values = np.array(
        [
            age,
            GENDER[gender],
            height,
            weight,
            ap_hi,
            ap_lo,
            LEVEL[cholesterol],
            LEVEL[gluc],
            int(smoke),
            int(alco),
            int(active),
        ],
        dtype=np.float64,
    )

    # Apply the training-set StandardScaler parameters.
    values[CONT_IDX] = (
        values[CONT_IDX] - SCALER_MEAN
    ) / SCALER_SCALE

    input_tensor = torch.tensor(
        values,
        dtype=torch.float32,
        device=DEVICE,
    ).unsqueeze(0)

    with torch.inference_mode():
        logits = model(input_tensor)
        probability = torch.softmax(logits, dim=1)[0, 1].item()

    bmi = weight / (height / 100) ** 2
    risk_label = "HIGHER MODEL-ESTIMATED RISK" if probability >= THRESHOLD else "LOWER MODEL-ESTIMATED RISK"

    probability_text = f"{probability * 100:.1f}%"
    risk_text = f"{risk_label} (classification threshold: {THRESHOLD:.0%})"
    bmi_text = f"{bmi:.1f} kg/m²"

    if warning:
        gr.Warning(warning)

    return probability_text, risk_text, bmi_text


# ============================================================
# Gradio interface
# ============================================================

demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Age (years)", value=50, precision=1),
        gr.Dropdown(
            choices=list(GENDER.keys()),
            value="Female (1)",
            label="Gender",
        ),
        gr.Number(label="Height (cm)", value=165, precision=1),
        gr.Number(label="Weight (kg)", value=70, precision=1),
        gr.Number(label="Systolic BP (ap_hi, mmHg)", value=120, precision=0),
        gr.Number(label="Diastolic BP (ap_lo, mmHg)", value=80, precision=0),
        gr.Dropdown(
            choices=list(LEVEL.keys()),
            value="1 - Normal",
            label="Cholesterol",
        ),
        gr.Dropdown(
            choices=list(LEVEL.keys()),
            value="1 - Normal",
            label="Glucose",
        ),
        gr.Checkbox(label="Smoker"),
        gr.Checkbox(label="Alcohol intake"),
        gr.Checkbox(label="Physically active", value=True),
    ],
    outputs=[
        gr.Textbox(label="Model-estimated probability"),
        gr.Textbox(label="Model classification"),
        gr.Textbox(label="Calculated BMI"),
    ],
    examples=[
        [
            52, "Female (1)", 165, 64, 120, 80,
            "1 - Normal", "1 - Normal", False, False, True,
        ],
        [
            60, "Male (2)", 172, 92, 160, 100,
            "3 - Well above normal", "2 - Above normal", True, False, False,
        ],
    ],
    cache_examples=False,
    title="Cardiovascular Disease Risk Demo",
    description=(
        "An educational demonstration using the project's trained "
        "CardiovascularDNN model. This output is a model estimate, "
        "not a medical diagnosis or medical advice."
    ),
)


if __name__ == "__main__":
    demo.launch(
        share=True,
        debug=True,
    )
