"""SmartWaste Flask app: routes and input checks only.

All model code lives in src/. Run with:  python app.py

AI use: written with help from Claude (Anthropic) for Milestone 3; I reviewed, ran and tested it.
"""
import base64
from pathlib import Path

from flask import Flask, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from src.inference import Predictor
from src.preprocessing import InvalidImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD_MB = 10
# Interface choice, not a training setting: below this the page warns that
# the model is unsure. Softmax scores are not calibrated probabilities.
LOW_CONFIDENCE = 0.50


def create_app(predictor=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    app.predictor = predictor or Predictor()

    def page(status=200, **context):
        return render_template("index.html", low_confidence=LOW_CONFIDENCE,
                               max_mb=MAX_UPLOAD_MB, **context), status

    @app.get("/")
    def index():
        return page()

    @app.post("/predict")
    def predict():
        upload = request.files.get("image")
        if upload is None or upload.filename == "":
            return page(400, error="No file was selected. Please choose a JPG or PNG image.")
        if Path(upload.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
            return page(400, error="Unsupported file type. Please upload a JPG or PNG image.")
        data = upload.read()
        try:
            result = app.predictor.predict(data)
        except InvalidImageError as exc:
            return page(400, error=f"{exc} Please upload a JPG or PNG photo.")
        # Show the photo back to the user without saving it on disk.
        mime = "image/png" if upload.filename.lower().endswith(".png") else "image/jpeg"
        preview = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
        return page(result=result, preview=preview, filename=upload.filename)

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return page(413, error=f"The file is larger than {MAX_UPLOAD_MB} MB.")

    return app


if __name__ == "__main__":
    # 127.0.0.1: only this laptop can open the app. debug=False for the demo.
    # Port 5050, not 5000: on macOS 12+ port 5000 is used by AirPlay Receiver.
    create_app().run(host="127.0.0.1", port=5050, debug=False)
