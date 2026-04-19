"""Lookup Caltech index metadata for a given image name."""

import argparse
import os
import pickle
from typing import Any, Dict, List


def load_metadata(meta_path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")
    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)
    if not isinstance(metadata, list):
        raise ValueError(f"Expected metadata list in {meta_path}, got {type(metadata)}")
    return metadata


def find_metadata_entries(metadata: List[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
    query_norm = query.strip()
    query_basename = os.path.basename(query_norm)
    matches: List[Dict[str, Any]] = []

    for idx, meta in enumerate(metadata):
        file_name = meta.get("file_name")
        if not isinstance(file_name, str):
            continue
        if file_name == query_norm or file_name.endswith(query_norm):
            matches.append({"metadata_index": idx, **meta})
            continue
        if os.path.basename(file_name) == query_basename:
            matches.append({"metadata_index": idx, **meta})
            continue

    return matches


def format_match(match: Dict[str, Any]) -> str:
    return (
        f"metadata_index: {match['metadata_index']}\n"
        f"dataset_idx: {match.get('dataset_idx')}\n"
        f"label: {match.get('label')}\n"
        f"file_name: {match.get('file_name')}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Lookup index metadata for a Caltech image name")
    parser.add_argument("image_name", help="Image name or relative path to search in metadata")
    parser.add_argument("--meta-path", default="caltech_meta.pkl", help="Path to metadata pickle file")
    parser.add_argument("--index-path", default="caltech_index.faiss", help="Path to FAISS index file")
    parser.add_argument("--strict", action="store_true", help="Match only exact file_name entries, not basename-only matches")
    args = parser.parse_args()

    metadata = load_metadata(args.meta_path)
    matches = find_metadata_entries(metadata, args.image_name)

    if args.strict:
        query_norm = args.image_name.strip()
        matches = [m for m in matches if m.get("file_name") == query_norm]

    if not matches:
        print(f"No metadata entries found for image_name={args.image_name}")
        return

    print(f"Loaded metadata entries: {len(metadata)}")
    print(f"Matched entries: {len(matches)}\n")

    try:
        import faiss  # type: ignore
        if os.path.exists(args.index_path):
            index = faiss.read_index(args.index_path)
            print(f"FAISS index loaded: {args.index_path}")
            print(f"Index ntotal: {index.ntotal}, dim: {index.d}\n")
        else:
            print(f"FAISS index file not found: {args.index_path}\n")
    except Exception as exc:
        print(f"Unable to load FAISS index: {exc}\n")

    for match in matches:
        print(format_match(match))
        print("---")


if __name__ == "__main__":
    main()
