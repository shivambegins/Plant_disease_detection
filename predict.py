import sys
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array

import cv2

IMG_SIZE = 224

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

def preprocess_image(path):
    img = load_img(path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)

def make_gradcam_heatmap(img_array, model, last_conv_layer_name="top_activation"):
    last_conv_layer = model.get_layer(last_conv_layer_name)
    grad_model = tf.keras.models.Model(
        [model.inputs], [last_conv_layer.output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def overlay_heatmap(img_path, heatmap, out_path="gradcam_cli.jpg"):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = (255 * heatmap).astype("uint8")
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    superimposed = (0.4 * heatmap_color + img).astype("uint8")
    cv2.imwrite(out_path, cv2.cvtColor(superimposed, cv2.COLOR_RGB2BGR))
    return out_path

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_cli.py path/to/image.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print("File not found:", image_path)
        sys.exit(1)

    model = load_model("efficientnet_finetuned.keras")
    arr = preprocess_image(image_path)
    preds = model.predict(arr)
    idx = int(np.argmax(preds[0]))
    conf = float(preds[0][idx])
    print("Predicted:", CLASS_LABELS[idx], "| Confidence:", round(conf * 100, 2), "%")

    heatmap = make_gradcam_heatmap(arr, model)
    out = overlay_heatmap(image_path, heatmap)
    print("Grad-CAM saved as:", out)
