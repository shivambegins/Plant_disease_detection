import os
import uuid
import json
import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request, redirect, url_for, flash
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array
import cv2

app = Flask(__name__)
app.secret_key = "super_secret_x_plant_ai"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
GRADCAM_FOLDER = os.path.join(BASE_DIR, "static", "gradcam")

REMEDIES_EN = os.path.join(BASE_DIR, "remedies_en.json")
REMEDIES_HI = os.path.join(BASE_DIR, "remedies_hi.json")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(GRADCAM_FOLDER, exist_ok=True)

# ---------------------------------
# LOAD MODEL
# ---------------------------------
MODEL_PATH = os.path.join(BASE_DIR, "efficientnet_finetuned.keras")
print("Loading model:", MODEL_PATH)
# attempt to load model for inference; allow app to start if file is missing
model = None
try:
    # load only for inference to avoid requiring optimizer state
    model = load_model(MODEL_PATH, compile=False)
except Exception as e:
    print(f"Warning: could not load model at {MODEL_PATH}: {e}")
    model = None

IMG_SIZE = 224

# ---------------------------------
# CLASS LABELS — order must match training
# ---------------------------------
CLASS_LABELS = [
    'Apple_Scab_Leaf', 'Apple___Apple_scab', 'Apple___Black_rot',
    'Apple___Cedar_apple_rust', 'Apple___healthy', 'Apple_leaf',
    'Apple_rust_leaf', 'Bell_pepper_leaf', 'Bell_pepper_leaf_spot',
    'Blueberry___healthy', 'Blueberry_leaf',
    'Cherry_(including_sour)___Powdery_mildew',
    'Cherry_(including_sour)___healthy', 'Cherry_leaf',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight',
    'Corn_(maize)___healthy', 'Corn_Gray_leaf_spot', 'Corn_leaf_blight',
    'Corn_rust_leaf', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot',
    'Peach___healthy', 'Peach_leaf', 'Pepper,_bell___Bacterial_spot',
    'Pepper,_bell___healthy', 'Potato___Early_blight',
    'Potato___Late_blight', 'Potato___healthy', 'Potato_leaf_early_blight',
    'Potato_leaf_late_blight', 'Raspberry___healthy', 'Raspberry_leaf',
    'Soyabean_leaf', 'Soybean___healthy', 'Squash_Powdery_mildew_leaf',
    'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch',
    'Strawberry___healthy', 'Strawberry_leaf', 'Tomato_Early_blight_leaf',
    'Tomato_Septoria_leaf_spot', 'Tomato___Bacterial_spot',
    'Tomato___Early_blight', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy', 'Tomato_leaf', 'Tomato_leaf_bacterial_spot',
    'Tomato_leaf_late_blight', 'Tomato_leaf_mosaic_virus',
    'Tomato_leaf_yellow_virus', 'Tomato_mold_leaf', 'grape_leaf',
    'grape_leaf_black_rot'
]


# --------------------------------------
# JSON LOADER (English / Hindi)
# --------------------------------------
def load_remedies(language="en"):
    path = REMEDIES_EN
    if language == "hi" and os.path.exists(REMEDIES_HI):
        path = REMEDIES_HI

    if not os.path.exists(path):
        return {}

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------
# Preprocess Image
# --------------------------------------
def preprocess_image(path):
    img = load_img(path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = img_to_array(img)
    arr = arr / 255.0
    return np.expand_dims(arr, axis=0)


# --------------------------------------
# GRAD-CAM
# --------------------------------------
def make_gradcam_heatmap(img_array, model, last_conv_layer_name="top_activation", pred_index=None):
    last_conv = model.get_layer(last_conv_layer_name)
    grad_model = tf.keras.Model([model.inputs], [last_conv.output, model.output])

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_output = preds[:, pred_index]

    grads = tape.gradient(class_output, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_out = conv_out[0]
    heatmap = conv_out @ pooled[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def save_gradcam_overlay(original_img_path, heatmap, save_path):
    img = cv2.imread(original_img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)

    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(img, 0.6, heatmap_color, 0.4, 0)
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, overlay_bgr)

    return save_path


# --------------------------------------
# SIMPLE WEATHER RISK
# --------------------------------------
def compute_disease_risk(temp, humidity, rainfall):
    try:
        temp = float(temp)
        humidity = float(humidity)
        rainfall = float(rainfall)
    except:
        return "Unknown", "Insufficient data."

    score = 0

    if humidity >= 80:
        score += 2
    elif humidity >= 60:
        score += 1

    if rainfall >= 20:
        score += 2
    elif rainfall >= 5:
        score += 1

    if 18 <= temp <= 28:
        score += 2
    elif 16 <= temp <= 32:
        score += 1

    if score >= 5:
        return "High", "Weather highly supports disease spread — monitor frequently."
    elif score >= 3:
        return "Medium", "Moderate risk — keep checking fields."
    else:
        return "Low", "Low immediate risk."



# --------------------------------------
# PREDICT + GRAD-CAM
# --------------------------------------
def predict_disease(image_path):
    img_array = preprocess_image(image_path)

    preds = model.predict(img_array)
    idx = int(np.argmax(preds[0]))
    confidence = float(preds[0][idx])

    class_name = CLASS_LABELS[idx]

    heatmap = make_gradcam_heatmap(img_array, model)
    gradcam_file = f"{uuid.uuid4().hex}.jpg"
    gradcam_path = os.path.join(GRADCAM_FOLDER, gradcam_file)

    save_gradcam_overlay(image_path, heatmap, gradcam_path)

    gradcam_url = url_for("static", filename=f"gradcam/{gradcam_file}")
    return class_name, confidence, gradcam_url


# --------------------------------------
# ROUTES
# --------------------------------------
@app.route("/")
def index():
    return render_template("index.html", weather=None)


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        flash("Model not available on server. Place efficientnet_finetuned.keras in project root to enable predictions.")
        return redirect(url_for("index"))
    if "file" not in request.files:
        flash("Please upload a leaf image.")
        return redirect(url_for("index"))

    file = request.files["file"]
    if file.filename == "":
        flash("Please upload a leaf image.")
        return redirect(url_for("index"))

    lang = request.form.get("language", "en")

    temperature = request.form.get("temperature")
    humidity = request.form.get("humidity")
    rainfall = request.form.get("rainfall")

    # Save image
    filename = f"{uuid.uuid4().hex}_{file.filename}"
    image_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(image_path)

    # Predict
    predicted_class, confidence, gradcam_url = predict_disease(image_path)

    remedies = load_remedies(lang)

    remedy = remedies.get(predicted_class, {
        "crop": "Unknown",
        "disease": predicted_class,
        "cause": "No information available.",
        "symptoms": "No information available.",
        "treatment": "No information available.",
        "prevention": "No information available."
    })

    risk_level, risk_msg = compute_disease_risk(temperature, humidity, rainfall)

    return render_template(
        "result.html",
        prediction_label=predicted_class,
        confidence=confidence,
        remedy=remedy,
        gradcam_url=gradcam_url,
        image_url=url_for("static", filename=f"uploads/{filename}"),
        weather=None,
        risk_level=risk_level,
        risk_msg=risk_msg
    )


if __name__ == "__main__":
    app.run(debug=True)
