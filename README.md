# Plant Disease Detection

This repository contains a Flask-based web app and training scripts for plant disease detection using deep learning models.

## Contents
- `app.py` - Flask app to upload images and get predictions.
- `train.py`, `fine_tune.py` - training and fine-tuning scripts.
- `predict.py` - inference helper script.
- `combined_dataset/`, `final_dataset/` - dataset folders (not included in repo).

## Notes
- Large datasets and pretrained model weights are intentionally excluded. Do not commit datasets or large model files.
- Model weights (e.g., `.h5`, `.keras`, `.pt`) should be stored separately.

## Quickstart
1. Create a virtual environment and activate it:

```powershell
python -m venv .venv
& .venv\Scripts\Activate.ps1
```

2. Install recommended packages:

```powershell
pip install -r requirements.txt
```

3. Run the app:

```powershell
python app.py
```

The app will be available at `http://127.0.0.1:5000/` by default.

## Recommended packages
- tensorflow
- keras
- opencv-python
- numpy
- flask
- pillow

Create a `requirements.txt` with pinned versions before deployment.

## Contributing
- Please open issues or pull requests for improvements.
- Avoid adding large datasets or model weights to the repo.

## License
Specify a license for this repository if desired.
