/* StyleMatch - front end.
 *
 * Matching happens in the browser: the VGG16 vectors are already computed,
 * so we only need cosine similarity, which is a dot product of unit vectors.
 */

const state = {
  products: [],
  vectors: {},
  dim: 0,
  queryId: null,
  category: "All",
  uploadAvailable: false,
};

const els = {
  grid: document.getElementById("grid"),
  resultsGrid: document.getElementById("results-grid"),
  results: document.getElementById("results"),
  chips: document.getElementById("chips"),
  count: document.getElementById("count"),
  queryName: document.getElementById("query-name"),
  queryMeta: document.getElementById("query-meta"),
  queryThumb: document.getElementById("query-thumb"),
  clearBtn: document.getElementById("clear-btn"),
  uploadBtn: document.getElementById("upload-btn"),
  uploadHint: document.getElementById("upload-hint"),
  fileInput: document.getElementById("file-input"),
};

const imgUrl = (p) => `images/products/${p.file}`;
const money = (n) => "₹" + n.toLocaleString("en-IN");

function cosine(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i += 1) dot += a[i] * b[i];
  return dot;
}

function rank(queryVector, limit = 6) {
  return state.products
    .map((p) => ({ product: p, score: cosine(queryVector, state.vectors[p.id]) }))
    .sort((x, y) => y.score - x.score)
    .slice(0, limit);
}

function cardHTML(product, opts = {}) {
  const { score, rankPos } = opts;
  const pct = score !== undefined ? Math.round(score * 100) : null;
  const badge = pct !== null
    ? `<span class="match${pct >= 60 ? " hot" : ""}">${pct}% match</span>`
    : "";
  const rankBadge = rankPos ? `<span class="rank">${rankPos}</span>` : "";
  return `
    <button class="card" data-id="${product.id}" aria-label="Find items similar to ${product.name}">
      <div class="card-img">
        <img src="${imgUrl(product)}" alt="${product.name}" loading="lazy">
        ${badge}${rankBadge}
      </div>
      <div class="card-body">
        <span class="card-cat">${product.category}</span>
        <p class="card-name">${product.name}</p>
        <span class="card-price">${money(product.price)}</span>
      </div>
    </button>`;
}

function renderCatalogue() {
  const list = state.category === "All"
    ? state.products
    : state.products.filter((p) => p.category === state.category);

  els.grid.innerHTML = list.map((p) => cardHTML(p)).join("");
  els.count.textContent = `${list.length} item${list.length === 1 ? "" : "s"}` +
    (state.category === "All" ? "" : ` in ${state.category}`);
}

function renderChips() {
  const categories = ["All", ...new Set(state.products.map((p) => p.category))];
  els.chips.innerHTML = categories
    .map((c) => `<button class="chip" data-cat="${c}" aria-pressed="${c === state.category}">${c}</button>`)
    .join("");
}

function showResults(product, results) {
  state.queryId = product ? product.id : null;

  els.results.hidden = false;
  els.queryName.textContent = product ? product.name : "Your photo";
  els.queryMeta.textContent = product
    ? `${product.category} · ${money(product.price)}`
    : "Compared with the full catalogue";
  els.queryThumb.style.backgroundImage = product
    ? `url("${imgUrl(product)}")`
    : "none";

  els.resultsGrid.innerHTML = results
    .map((r, i) => cardHTML(r.product, { score: r.score, rankPos: i + 1 }))
    .join("");

  els.results.scrollIntoView({ behavior: "smooth", block: "start" });
}

function recommendByProduct(id) {
  const product = state.products.find((p) => p.id === id);
  if (!product) return;
  document.getElementById("query-thumb").style.backgroundImage = `url("${imgUrl(product)}")`;
  const results = rank(state.vectors[id]).filter((r) => r.product.id !== id).slice(0, 6);
  showResults(product, results);
}

function clearResults() {
  state.queryId = null;
  els.results.hidden = true;
  els.resultsGrid.innerHTML = "";
}

/* ---------- upload (needs the Flask server) ---------- */
async function recommendByUpload(file) {
  const body = new FormData();
  body.append("image", file);

  els.results.hidden = false;
  els.queryName.textContent = file.name;
  els.queryMeta.textContent = "Reading your photo with VGG16…";
  els.queryThumb.style.backgroundImage = "none";
  els.resultsGrid.innerHTML = "";
  els.results.scrollIntoView({ behavior: "smooth", block: "start" });

  try {
    const res = await fetch("api/recommend", { method: "POST", body });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || "Server error");
    const data = await res.json();
    els.queryMeta.textContent = "Closest matches in the catalogue";
    els.resultsGrid.innerHTML = data.results.map((r, i) =>
      cardHTML(r, { score: r.score, rankPos: i + 1 })).join("");
  } catch (err) {
    els.queryMeta.textContent = `Could not read the photo: ${err.message}`;
  }
}

async function checkUploadSupport() {
  try {
    const res = await fetch("api/health");
    if (!res.ok) return;
    const data = await res.json();
    state.uploadAvailable = Boolean(data.upload);
  } catch {
    state.uploadAvailable = false; // static hosting, no server
  }
  els.uploadBtn.hidden = !state.uploadAvailable;
  els.uploadHint.hidden = !state.uploadAvailable;
}

/* ---------- events ---------- */
document.addEventListener("click", (event) => {
  const card = event.target.closest(".card");
  if (card) return recommendByProduct(card.dataset.id);

  const chip = event.target.closest(".chip");
  if (chip) {
    state.category = chip.dataset.cat;
    renderChips();
    renderCatalogue();
  }
});

els.clearBtn.addEventListener("click", clearResults);

els.uploadBtn.addEventListener("click", () => els.fileInput.click());
els.fileInput.addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (file) recommendByUpload(file);
  event.target.value = "";
});

/* ---------- boot ---------- */
async function boot() {
  let catalogue, embeddings;
  try {
    const [catRes, vecRes] = await Promise.all([
      fetch("data/products.json"),
      fetch("data/embeddings.json"),
    ]);
    catalogue = await catRes.json();
    embeddings = await vecRes.json();
  } catch (err) {
    // data/embeddings.json is built from the photos, not stored in git.
    els.count.textContent = "No index yet. Run  python build_index.py  once, then reload.";
    console.error(err);
    return;
  }

  state.products = catalogue.products;
  state.dim = embeddings.dim;
  embeddings.ids.forEach((id, i) => { state.vectors[id] = embeddings.vectors[i]; });

  renderChips();
  renderCatalogue();
  checkUploadSupport();

  // A link like #item=denim-jacket opens straight on a comparison.
  const wanted = new URLSearchParams(location.hash.replace("#", "?")).get("item");
  if (wanted && state.vectors[wanted]) recommendByProduct(wanted);
}

boot();
