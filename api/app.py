from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError
import json
import os
import pickle
import sys


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
MODEL_DIR = os.path.join(PROJECT_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "brain_tumor_model.pkl")
METADATA_PATH = os.path.join(MODEL_DIR, "metadata.json")

sys.path.append(MODEL_DIR)
from preprocessing import preprocess_image  # noqa: E402


app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def confidence_level(confidence):
    if confidence >= 0.80:
        return "Tinggi"
    if confidence >= 0.60:
        return "Sedang"
    return "Rendah"


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "message": "API Deteksi Tumor Otak berjalan",
        "endpoint": "/predict",
        "method": "POST",
        "model_accuracy": metadata.get("accuracy"),
        "dataset_counts": metadata.get("dataset_counts"),
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "image" not in request.files:
            return jsonify({
                "status": "error",
                "message": "Field file 'image' wajib diisi"
            }), 400

        file = request.files["image"]

        if file.filename == "":
            return jsonify({
                "status": "error",
                "message": "Nama file kosong"
            }), 400

        if not allowed_file(file.filename):
            return jsonify({
                "status": "error",
                "message": "Format file harus jpg, jpeg, atau png"
            }), 400

        try:
            with Image.open(file.stream) as image:
                input_data = preprocess_image(image)
        except UnidentifiedImageError:
            return jsonify({
                "status": "error",
                "message": "File tidak dapat dibaca sebagai gambar"
            }), 400

        prediction = int(model.predict(input_data)[0])
        probabilities = model.predict_proba(input_data)[0]
        class_probabilities = {
            int(class_label): float(probabilities[index])
            for index, class_label in enumerate(model.classes_)
        }

        tumor_probability = class_probabilities.get(1, 0.0)
        no_tumor_probability = class_probabilities.get(0, 0.0)
        confidence = tumor_probability if prediction == 1 else no_tumor_probability

        class_names = metadata.get("class_names", {})
        result = class_names.get(str(prediction), "Terdeteksi Tumor Otak" if prediction == 1 else "Tidak Terdeteksi Tumor Otak")

        return jsonify({
            "status": "success",
            "prediction": prediction,
            "result": result,
            "probability": round(float(tumor_probability), 4),
            "tumor_probability": round(float(tumor_probability), 4),
            "no_tumor_probability": round(float(no_tumor_probability), 4),
            "confidence": round(float(confidence), 4),
            "confidence_level": confidence_level(confidence),
            "filename": file.filename,
        })

    except Exception as exc:
        return jsonify({
            "status": "error",
            "message": str(exc)
        }), 500


if __name__ == "__main__":
    app.run(debug=True, port=5001, use_reloader=False)
