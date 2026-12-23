# FAISS + Caltech-101 + TenSEAL Example

This workspace contains an example demonstrating FAISS index search with image embeddings computed by CLIP on the Caltech-101 dataset, including encrypted query capabilities using TenSEAL homomorphic encryption.

## Overview

The project provides scripts for:
- Building a FAISS index from Caltech-101 images using CLIP embeddings
- Querying the index with three different search strategies (normal, Tiptoe, average)
- Performing batch text queries from a CSV file
- Supporting both plaintext and encrypted queries using TenSEAL

## Files

- `scripts/build_index.py` - Build a FAISS index with CLIP image embeddings and cluster metadata
- `scripts/query_index_normal.py` - Query index with global (non-clustered) search
- `scripts/query_index_tiptoe.py` - Query index with Tiptoe cluster-based search
- `scripts/query_index_average.py` - Query index with average cluster search
- `scripts/query_text_batch.py` - Batch query runner for CSV input
- `scripts/utils.py` - Utility functions for CLIP model loading and data processing
- `requirements.txt` - Python dependencies

## Quick Start

### Step 0: Environment Setup

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 1: Build Index

Build a FAISS index from Caltech-101 dataset using CLIP embeddings. The dataset is downloaded into `--root` if it is not already there:

```bash
python ./scripts/build_index.py --root . --index-path caltech_index.faiss --meta-path caltech_meta.pkl --subset 200 --umap-dim 5 --n-clusters 5
```

**Options:**
- `--subset NUM` - Limit to NUM images for quick testing (remove for full dataset)
- `--device cuda` - Use GPU if available
- `--umap-3d` - Compute 3D UMAP coordinates
- `--umap-dim NUM` - UMAP dimensionality used for clustering (required for Steps 3-5)
- `--n-clusters NUM` - Number of clusters (required for Steps 3-5; increase it for the full dataset)
- `--max-cluster-size NUM` - Split clusters larger than this
- `--cluster-meta-path PATH` - Where to save cluster metadata (default: caltech_cluster_meta.pkl)
- `--umap-model-path PATH` - Where to save the UMAP model (default: caltech_umap_model.pkl)
- `--reuse-index` - Redo only the clustering, using the embeddings already stored in `--index-path`
- `--batch-size NUM` - Batch size for embedding computation (default: 32)

**Trying other cluster settings:**

Reuse the embeddings of an existing index and save each clustering under its own paths:

```bash
python ./scripts/build_index.py --reuse-index --index-path caltech_index.faiss --umap-dim 2 --n-clusters 100 --max-cluster-size 50 --cluster-meta-path runs/c100/cluster.pkl --umap-model-path runs/c100/umap.pkl
```

Then pass the same paths when querying:

```bash
python ./scripts/query_index_tiptoe.py --query-text "a dog" --cluster-meta-path runs/c100/cluster.pkl --umap-model-path runs/c100/umap.pkl
```

Run the build and the queries from the same directory, because cluster file locations are stored as relative paths.

### Step 2: Query with Normal (Global) Search

Query the index using global search with optional encryption:

**Plaintext query:**

```bash
python ./scripts/query_index_normal.py --query-text "a dog" --k 5
```

**Encrypted query:**

```bash
python ./scripts/query_index_normal.py --query-text "a dog" --k 5 --encrypt-query
```

**Options:**
- `--query-text TEXT` - Text query string
- `--query-image PATH` - Query using an image file
- `--query-imagedir PATH` - Query using all images in a directory
- `--k NUM` - Number of top results (default: 5)
- `--encrypt-query` - Use homomorphic encryption for query
- `--device cuda` - Use GPU if available
- `--hist-image PATH` - Save cosine similarity distribution histogram

### Step 3: Query with Tiptoe Cluster Search

Query using Tiptoe (cluster-based) search with optional encryption:

**Plaintext query:**

```bash
python ./scripts/query_index_tiptoe.py --query-text "a dog" --k 5
```

**Encrypted query:**

```bash
python ./scripts/query_index_tiptoe.py --query-text "a dog" --k 5 --encrypt-query
```

**Options:** (same as normal search, plus)
- `--cluster-meta-path PATH` - Path to cluster metadata (default: caltech_cluster_meta.pkl)
- `--umap-model-path PATH` - Path to UMAP model (default: caltech_umap_model.pkl)

### Step 4: Query with Average Cluster Search

Query using average cluster embeddings with optional encryption:

**Plaintext query:**

```bash
python ./scripts/query_index_average.py --query-text "a dog" --k 5
```

**Encrypted query:**

```bash
python ./scripts/query_index_average.py --query-text "a dog" --k 5 --encrypt-query
```

**Options:** (same as normal search, plus cluster-related options)

### Step 5: Batch Query from CSV

Run multiple queries from `query_text.csv` with optional encryption:

**Using default CSV file (plaintext):**

```bash
python ./scripts/query_text_batch.py
```

**With encryption:**

```bash
python ./scripts/query_text_batch.py --encrypt-query
```

**Using a custom script (e.g., query_index_normal.py):**

```bash
python ./scripts/query_text_batch.py --cmd query_index_normal.py
```

**Options:**
- `--csv-path PATH` - Path to CSV file (default: query/query_text.csv)
- `--cmd SCRIPT` - Query script to use (default: query_index_tiptoe.py)
- `--encrypt-query` - Add encryption to all queries
- `--k NUM` - Number of top results (default: 5)
- `--output-json PATH` - Save results as JSON (optional)
- `--index-path PATH`, `--meta-path PATH` - Index and metadata to query
- `--cluster-meta-path PATH` - Cluster metadata to use (Tiptoe and average only)
- `--umap-model-path PATH` - UMAP model to use (Tiptoe only)

## Notes

- **Full vs. subset mode**: For meaningful results, build the index using the full Caltech-101 dataset by removing `--subset`
- **GPU acceleration**: If you have CUDA-compatible GPU and PyTorch, pass `--device cuda` to speed up embedding computation
- **Encryption overhead**: Using `--encrypt-query` adds computational overhead for homomorphic encryption
- **Default paths**: Default index and metadata paths are `caltech_index.faiss` and `caltech_meta.pkl`

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

### Dependencies Licenses

This project uses the following open-source libraries:
- **FAISS** - MIT License
- **CLIP** - MIT License
- **TenSEAL** - Apache 2.0 License
- **Matplotlib** - Matplotlib License (BSD-compatible)
- **PyTorch** - BSD License
- **torchvision** - BSD License
- **scikit-learn** - BSD License
- **UMAP** - BSD License
