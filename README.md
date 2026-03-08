# FAISS + Caltech-101 example

This workspace contains a small example to test FAISS with image embeddings computed by CLIP on the Caltech-101 dataset.

Files:
- `scripts/build_faiss_caltech101.py` - build a FAISS index (or query it) using CLIP image features.
- `requirements.txt` - Python packages needed.

Quick steps (PowerShell on Windows):

1) Create & activate a virtual environment (if you haven't already):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install requirements:

```powershell
pip install -r requirements.txt
```

3) Run a small build (uses Caltech-101 downloader and will fetch images):

```powershell
python .\scripts\build_faiss_caltech101.py --mode build --root . --subset 200 --index-path caltech_index.faiss --meta-path caltech_meta.pkl
```

4) Query the index with an image:

```powershell
python .\scripts\build_faiss_caltech101.py --mode query --index-path caltech_index.faiss --meta-path caltech_meta.pkl --query-image path\to\query.jpg --k 5
```

Quick steps (WSL / Linux):

1) Create & activate a virtual environment (if you haven't already):

```bash
python -m venv .venv
source .venv/bin/activate
```

2) Install requirements:

```bash
pip install -r requirements.txt
```

3) Run a small build (uses Caltech-101 downloader and will fetch images):

```bash
python ./scripts/build_faiss_caltech101.py --mode build --root . --subset 200 --index-path caltech_index.faiss --meta-path caltech_meta.pkl
```

4) Query the index with an image:

```bash
python ./scripts/build_faiss_caltech101.py --mode query --index-path caltech_index.faiss --meta-path caltech_meta.pkl --query-image path/to/query.jpg --k 5
```

Notes:
- For more meaningful results, build the index using the full dataset (remove `--subset`).
- If you have GPU and a compatible PyTorch build, pass `--device cuda` to use GPU for embeddings.
- FAISS CPU builds may be slower but work for testing.
