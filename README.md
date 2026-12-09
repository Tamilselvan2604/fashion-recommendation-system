# Fashion Recommendation System

A visual fashion search engine. Pick a product photo and the app finds the
items in the catalogue that look most like it. No tags, no text search - the
matching uses the image itself.

Built with **VGG16 deep features** and **cosine similarity**.

**Author:** Tamilselvan M - B.Tech Artificial Intelligence and Data Science

---

## How it works

1. **Read the image.** Each product photo goes through VGG16 (trained on
   ImageNet, top layer removed, max pooling). The output is a **512-number
   vector** that describes the look of the item: colour, texture, shape.
2. **Normalise.** Each vector is scaled to length 1.
3. **Compare.** The cosine similarity of two unit vectors is their dot
   product. A score near 1 means the two items look alike; near 0 means they
   do not.
4. **Rank.** The app returns the closest items, highest score first, and shows
   the score as a match percentage.

Example from the real index:

| Query | Top matches (cosine) |
| --- | --- |
| Blue Denim Jacket | Black Leather Jacket 0.73, Yellow Kurta 0.73, Grey Hoodie 0.72 |
| Blue Slim Jeans | Black Formal Trousers 0.66, Blue Denim Jacket 0.52 |
| Beige Trench Coat | Black Leather Jacket 0.75, Yellow Kurta 0.70 |
| Red Floral Dress | Yellow Kurta 0.57, Beige Trench Coat 0.56 |

The pairs make sense: jackets group with jackets, jeans with trousers, and
the dress groups with the other soft, patterned item. Nobody told the model
what a jacket is.

## Features

- **Two ways to query** - click any catalogue item, or upload your own photo.
- **No server needed for browsing** - the vectors ship with the page and the
  browser does the maths.
- **Upload needs Python** - a new photo has to go through VGG16, so that call
  goes to the Flask endpoint.
- **Category filter**, match scores, and a link that opens a comparison
  directly: `#item=denim-jacket`.

## Project structure

```
  index.html            page
  style.css             styles
  app.js                matching and rendering (cosine in the browser)
  app.py                Flask app: serves the page, adds /api/recommend
  build_index.py        runs VGG16 on every photo and writes the vectors
  data/products_src.json   catalogue you edit
  data/products.json       catalogue used by the page
  data/embeddings.json     the 512-number vectors, built by build_index.py
  images/products/         12 product photos
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python build_index.py
python app.py
```

Open port 3001 after that. `build_index.py` runs VGG16 on the 12 photos and
writes `data/embeddings.json`. That file is not in git, because it comes from
the model: build it once on your machine. The first run downloads the VGG16
weights (about 528 MB) and caches them.

Serve the folder over HTTP (the Flask app above, or a static server) so the
page can read its JSON files.

## Add your own products

1. Put the photo in `images/products/`.
2. Add a line to `data/products_src.json` with `id`, `name`, `category`,
   `price` and `file`.
3. Rebuild the index with `python build_index.py`.

## API

`POST /api/recommend` - form field `image` (JPEG, PNG or WebP).

```json
{"query":"blue-jeans.webp","results":[{"id":"black-trousers","score":0.66}]}
```

`GET /api/health` returns the item count.

## Tech

Python, Flask, TensorFlow / Keras (VGG16), NumPy, Pillow, HTML, CSS and
vanilla JavaScript.

## Limits and next steps

- 12 products here. The same code works for thousands: the vectors are only
  512 numbers each, about 2 KB per item.
- VGG16 reads colour and texture well. It does not read labels, logos or
  size. A model trained on fashion data (for example FashionCLIP) would match
  style better than ImageNet features.
- Next: store the vectors in a vector database and add a "shop the look"
  page that pairs items across categories.

## Images

The 12 product photos were generated for this demo. Replace them with your
own catalogue images before any commercial use.
