"""
Fashion Recommendation System - web app.

The page also works with no server at all: the browser loads the VGG16
vectors from data/embeddings.json and compares them itself. This Flask app
adds one extra feature: upload your own photo, and the server runs VGG16 on it.

Run:  python app.py            then open http://127.0.0.1:3001
"""

import io
import json
import os
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).parent
PUBLIC = {".html", ".css", ".js", ".json", ".jpg", ".jpeg", ".png", ".webp", ".svg", ".ico"}

app = Flask(__name__, static_folder=None)

_model = None
_vectors = None
_catalogue = None


def get_index():
    global _vectors, _catalogue
    if _vectors is None:
        data = json.loads((ROOT / "data" / "embeddings.json").read_text())
        _vectors = np.array(data["vectors"], dtype="float32")
        _catalogue = json.loads((ROOT / "data" / "products.json").read_text())["products"]
    return _vectors, _catalogue


def get_model():
    global _model
    if _model is None:
        from tensorflow.keras.applications.vgg16 import VGG16
        _model = VGG16(weights="imagenet", include_top=False, pooling="max")
    return _model


def embed_bytes(file_bytes):
    """Turn an uploaded photo into a normalised 512-number VGG16 vector."""
    from PIL import Image
    from tensorflow.keras.applications.vgg16 import preprocess_input
    from tensorflow.keras.preprocessing.image import img_to_array

    image = Image.open(io.BytesIO(file_bytes)).convert("RGB").resize((224, 224))
    batch = np.expand_dims(img_to_array(image), axis=0)
    vector = get_model().predict(preprocess_input(batch), verbose=0)[0]
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


@app.get("/")
def home():
    return send_from_directory(ROOT, "index.html")


@app.get("/<path:filename>")
def assets(filename):
    """Serve the page files. Only web files leave the server, never the code."""
    if Path(filename).suffix.lower() not in PUBLIC:
        return jsonify({"error": "not found"}), 404
    return send_from_directory(ROOT, filename)


@app.get("/api/health")
def health():
    return jsonify({"ok": True, "upload": True, "items": len(get_index()[1])})


@app.post("/api/recommend")
def recommend():
    upload = request.files.get("image")
    if not upload:
        return jsonify({"error": "no image in request"}), 400
    if upload.mimetype not in {"image/jpeg", "image/png", "image/webp"}:
        return jsonify({"error": "send a JPEG, PNG or WebP image"}), 400

    vectors, catalogue = get_index()
    query = embed_bytes(upload.read())
    scores = vectors @ query  # unit vectors, so this is the cosine similarity

    order = np.argsort(-scores)[:8]
    results = [{**catalogue[i], "score": round(float(scores[i]), 4)} for i in order]
    return jsonify({"query": upload.filename, "results": results})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 3001)), debug=False)
