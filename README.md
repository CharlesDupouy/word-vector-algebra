# Word Vector Algebra

**Live App:** https://charlesdupouy.github.io/word-vector-algebra/

An interactive web application for experimenting with static whole-word embedding arithmetic (e.g., `king - man + woman ≈ queen`) and inspecting nearest-neighbor retrieval.

Includes two ways to run:
1. **Static / GitHub Pages (`docs/`)**: Downloads an `int8`-quantized top-50k GloVe pack (`~5.7 MB` total) directly in the user's browser session, caches it in `IndexedDB`, and runs all vector math, `k`-NN search, and 2D PCA in JavaScript.
2. **Local Python Server (`app.py`)**: FastAPI backend serving the full `336,602`-word GloVe 100d vocabulary (`float32`).

## Embedding & Retrieval Choices

- **Embedding**: **GloVe Wikipedia + Gigaword 6B (100d)** filtered to clean alphabetic/hyphenated whole words. Unlike subword LLM tokens (BPE) or contextual transformer states, static word embeddings map each whole word to a fixed point in semantic space where linear offsets correspond to semantic/syntactic relationships.
- **Retrieval (`k`-NN vs `1`-NN)**: Uses **exact `k`-NN by cosine similarity** over unit-normalized vectors with **input operand exclusion** enabled by default. Naive `1`-NN frequently snaps back to one of the input words (for example, `king - man + woman` returns `king` before `queen`), and `k`-NN exposes the surrounding semantic neighborhood when vector arithmetic is approximate.

## Deploy on GitHub Pages (`github.io`)

1. Commit and push the repository (including `docs/`).
2. In your GitHub repository: **Settings → Pages → Build and deployment → Deploy from a branch**, select your branch and `/docs` folder.
3. To test the static site locally:
   ```bash
   python3 -m http.server 8080 -d docs
   ```
4. To regenerate `docs/assets/` from `data/`:
   ```bash
   python3 export_static.py
   ```

## Local Python Backend

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

Then open `http://127.0.0.1:8000`.

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
