# LeafGuard AI — Plant Disease Detection

LeafGuard AI is a deep-learning plant disease detection web application. Upload a leaf image to receive a predicted disease label, confidence score, and a Grad-CAM heatmap showing which parts of the image influenced the prediction. The app also provides disease information and practical remedies in English or Hindi.

## What the project does

- Detects plant diseases from leaf images.
- Uses an EfficientNetB0 image-classification model with transfer learning and fine-tuning.
- Generates visual explanations with Grad-CAM.
- Displays the uploaded image beside its Grad-CAM visualization.
- Estimates low, medium, or high disease-spread risk from temperature, humidity, and rainfall.
- Provides disease causes, symptoms, treatment, and prevention guidance.
- Supports English and Hindi remedy information.

> **Note:** The weather risk result is a simple rule-based estimate, not a replacement for professional agricultural advice.

## Technology used

- **Python** — application and machine-learning scripts
- **Flask** — web server and routing
- **TensorFlow / Keras** — model training, fine-tuning, and inference
- **EfficientNetB0** — pretrained image-classification backbone
- **OpenCV** — image processing and Grad-CAM overlays
- **NumPy** — numerical operations and model input preparation
- **Pillow** — image loading and validation
- **HTML and CSS** — responsive web interface
- **JSON** — English and Hindi remedy data

## Project structure

| File | Purpose |
| --- | --- |
| `app.py` | Flask application for uploads, predictions, Grad-CAM, remedies, and weather risk |
| `train.py` | Trains the initial EfficientNetB0 classifier |
| `fine_tune.py` | Fine-tunes the higher layers of the trained model |
| `predict.py` | Command-line image prediction and Grad-CAM generation |
| `datacleaning.py` | Removes corrupt, duplicate, and blurry dataset images |
| `merge.py` | Merges related dataset classes into broader categories |
| `templates/index.html` | Image upload and input page |
| `templates/result.html` | Prediction and remedy results page |
| `remedies_en.json` | English disease guidance |
| `remedies_hi.json` | Hindi disease guidance |
| `static/uploads/` | Uploaded images used by the web app |

## How the model is trained

1. Clean the image dataset with `datacleaning.py`.
2. Merge related classes with `merge.py` when required.
3. Run `train.py` to train the classifier using image augmentation and an ImageNet-pretrained EfficientNetB0.
4. Run `fine_tune.py` to unfreeze selected higher-level layers and create `efficientnet_finetuned.keras`.
5. Keep the generated model file in the project root so the Flask app can load it.

The training scripts currently use a local dataset path, so update `DATASET_PATH` before training.

## Installation and usage

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the packages used by the project:

```bash
pip install flask tensorflow opencv-python numpy pillow
```

Place `efficientnet_finetuned.keras` in the project root, then start the application:

```bash
python app.py
```

Open `http://127.0.0.1:5000/` in a browser and upload a leaf image. Temperature, humidity, and rainfall are optional inputs for the weather-risk estimate.

For command-line inference:

```bash
python predict.py path/to/leaf-image.jpg
```

## Model and dataset files

Datasets and trained model weights are not included in this repository because of their size. The application starts without the model, but predictions require `efficientnet_finetuned.keras` in the project root. Do not commit datasets or large model files unless repository storage is configured for them.

## Limitations

- Predictions depend on the quality and coverage of the training dataset.
- A leaf image may not contain enough information for a reliable diagnosis.
- Remedy information is provided for guidance and should be verified with a qualified agricultural expert.
