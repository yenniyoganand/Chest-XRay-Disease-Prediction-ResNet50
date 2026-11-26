"""Flask web app. Run:  python app.py  then open http://127.0.0.1:5000"""
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import UnidentifiedImageError

import config
from predict import predict_image, load_model

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024


@app.route("/")
def index():
    return render_template("index.html", classes=list(config.DISPLAY_NAMES.values()))


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("file")
    if file is None or file.filename == "":
        return jsonify(error="No file selected."), 400
    if Path(file.filename).suffix.lower() not in config.ALLOWED_EXTENSIONS:
        return jsonify(error="Unsupported file type. Please upload a PNG, JPG or BMP image."), 400
    try:
        return jsonify(predict_image(file.stream))
    except FileNotFoundError as e:
        return jsonify(error=str(e)), 503
    except (UnidentifiedImageError, OSError):
        return jsonify(error="The file could not be read as an image."), 400
    except Exception as e:  # keep the server alive on unexpected errors
        return jsonify(error=f"Prediction failed: {e}"), 500


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"File too large (max {config.MAX_UPLOAD_MB} MB)."), 413


if __name__ == "__main__":
    try:
        load_model()
        print("Model loaded.")
    except FileNotFoundError as e:
        print("[WARNING]", e)
    app.run(debug=False, host="127.0.0.1", port=5000)
