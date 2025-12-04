from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Load model
MODEL_PATH = "best_model.pkl"
LABEL_ENCODER_PATH = "label_encoder.pkl"  # optional

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

# Try to load a label encoder (recommended). If not found, we'll accept numeric sex or map strings.
label_encoder = None
if os.path.exists(LABEL_ENCODER_PATH):
    try:
        label_encoder = joblib.load(LABEL_ENCODER_PATH)
    except Exception:
        label_encoder = None

def preprocess_input(pclass, sex, age):
    """
    Returns a 1-row DataFrame with columns in the order the model expects:
    Pclass, Sex, Age
    """
    # Convert types
    try:
        pclass = float(pclass)
    except:
        raise ValueError("Pclass must be numeric")

    # Sex handling:
    # - If label_encoder was saved, use it (expects original label values used during training).
    # - Otherwise accept numeric (0/1), or common strings: 'male'/'female' (case-insensitive).
    if label_encoder is not None:
        # If encoder expects strings, make sure we pass same dtype
        # We attempt to transform; if fails, raise helpful message.
        try:
            sex_trans = label_encoder.transform([sex])
        except Exception:
            # If user passed numeric, try casting to int and then to string if encoder was trained on strings
            try:
                sex_trans = label_encoder.transform([str(int(float(sex)))])
            except Exception as e:
                raise ValueError("Sex value not compatible with stored label encoder. "
                                 "Please provide the original labels used during training (e.g. 'male'/'female').")
        sex = float(sex_trans[0])
    else:
        # No encoder available: try to interpret sex
        if isinstance(sex, (int, float)) or (isinstance(sex, str) and sex.isdigit()):
            sex = float(sex)
        else:
            s = str(sex).strip().lower()
            if s in ("male", "m"):
                sex = 1.0
            elif s in ("female", "f"):
                sex = 0.0
            else:
                raise ValueError("Sex must be numeric (0/1) or 'male'/'female' if no encoder saved.")

    try:
        age = float(age)
    except:
        raise ValueError("Age must be numeric")

    df = pd.DataFrame([[pclass, sex, age]], columns=["Pclass", "Sex", "Age"])
    return df

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Accept JSON or form data
    data = request.get_json(silent=True)
    if data is None:
        data = request.form.to_dict()

    # Required fields
    pclass = data.get("Pclass") or data.get("pclass") or data.get("Pclass")
    sex = data.get("Sex") or data.get("sex")
    age = data.get("Age") or data.get("age")

    if pclass is None or sex is None or age is None:
        return jsonify({"error": "Missing one of required fields: Pclass, Sex, Age"}), 400

    # Preprocess & predict
    try:
        X = preprocess_input(pclass, sex, age)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": "Preprocessing failed: " + str(e)}), 500

    try:
        pred = model.predict(X)  # returns array-like
        pred_proba = None
        # If model has predict_proba, provide probability for class 1
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)
            # probability of class '1' (survived) — find column index for class 1
            # sklearn convention: columns are in sorted order of classes_
            if hasattr(model, "classes_"):
                # find index of class 1 if present
                try:
                    idx = list(model.classes_).index(1)
                    pred_proba = float(proba[0][idx])
                except ValueError:
                    pred_proba = float(proba[0][-1])  # fallback
            else:
                pred_proba = float(proba[0][-1])
        return jsonify({
            "prediction": int(pred[0]),
            "probability_survived": pred_proba
        })
    except Exception as e:
        return jsonify({"error": "Prediction failed: " + str(e)}), 500

if __name__ == "__main__":
    # Use debug=False in production
    app.run(host="0.0.0.0", port=5000, debug=True)
