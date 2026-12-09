"""
Build the image search index.

The VGG16 model reads every product image and turns it into a 512-number
vector (an "embedding"). Two items that look alike get vectors that point
in almost the same direction. The app then compares vectors with cosine
similarity to find look-alike products.

Run once:  python build_index.py

Output:
  data/products.json    catalogue without vectors (used by the UI)
  data/embeddings.json  the 512-number vectors, used for matching
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

BASE = Path(__file__).parent
SOURCE = BASE / "data" / "products_src.json"
IMAGES = BASE / "images" / "products"
OUT_DIR = BASE / "data"
SIZE = (224, 224)


def load_model():
    """VGG16 without the top layer: gives features, not class scores."""
    return VGG16(weights="imagenet", include_top=False, pooling="max")


def embed(model, path):
    """Turn one image file into a normalised 512-number vector."""
    image = Image.open(path).convert("RGB").resize(SIZE)
    batch = np.expand_dims(img_to_array(image), axis=0)
    vector = model.predict(preprocess_input(batch), verbose=0)[0]
    norm = np.linalg.norm(vector)
    return (vector / norm) if norm else vector


def main():
    products = json.loads(SOURCE.read_text())["products"]
    model = load_model()

    vectors, kept = [], []
    for item in products:
        path = IMAGES / item["file"]
        if not path.exists():
            print(f"skip, image missing: {item['file']}")
            continue
        vectors.append(embed(model, path).round(6).tolist())
        kept.append(item)
        print(f"embedded {item['name']}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "products.json").write_text(json.dumps({"products": kept}, indent=2))
    (OUT_DIR / "embeddings.json").write_text(json.dumps({
        "model": "VGG16 (ImageNet weights, include_top=False, max pooling)",
        "dim": len(vectors[0]) if vectors else 0,
        "ids": [p["id"] for p in kept],
        "vectors": vectors,
    }))

    print(f"\nindex ready: {len(kept)} items, {len(vectors[0])} numbers each")
    print(f"written to {OUT_DIR}")


if __name__ == "__main__":
    main()
