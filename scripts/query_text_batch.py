"""Batch query runner for query_text.csv using query_index_tiptoe.py."""

import argparse
import csv
import json
import os
import subprocess
import sys
from typing import Any, Dict, List

DEFAULT_CMD = "query_index_tiptoe.py"
# CMD = "query_index_tiptoe.py"
# CMD = "query_index_average.py"
DEFAULT_CSV_PATH = os.path.join("query", "query_text.csv")
# DEFAULT_SCRIPT_PATH = os.path.join("scripts", CMD)

# Options forwarded to the query script only when they are given.
PATH_OPTIONS = ("--index-path", "--meta-path", "--cluster-meta-path", "--umap-model-path")


def run_query_command(query: str, k: int, encrypt_query: bool, script_path: str, path_args: List[str]) -> str:
    """Run the CMD script for a single query and return captured output."""
    cmd = [sys.executable, script_path, "--query-text", query, "--k", str(k), *path_args]
    if encrypt_query:
        cmd.append("--encrypt-query")

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed for query: {query}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    return result.stdout.strip()


def resolve_script_path(cmd: str) -> str:
    """Return cmd if it is an existing path, otherwise look for it next to this file."""
    if os.path.isfile(cmd):
        return cmd
    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), cmd)
    if not os.path.isfile(script_path):
        raise FileNotFoundError(f"Query script not found: {cmd}")
    return script_path


def load_queries(csv_path: str) -> List[Dict[str, str]]:
    """Load queries from the CSV file with columns query and possible_categories."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    rows: List[Dict[str, str]] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "query" not in reader.fieldnames or "possible_categories" not in reader.fieldnames:
            raise ValueError("CSV file must contain 'query' and 'possible_categories' columns.")
        for row in reader:
            rows.append({
                "query": row["query"].strip(),
                "possible_categories": row["possible_categories"].strip(),
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch run CMD over query_text.csv")
    parser.add_argument("--csv-path", default=DEFAULT_CSV_PATH, help="Path to query_text.csv")
    parser.add_argument("--k", type=int, default=5, help="Number of top results")
    parser.add_argument("--encrypt-query", action="store_true", help="Add --encrypt-query to each query command")
    parser.add_argument("--cmd", default=DEFAULT_CMD, help="Command script name (default: query_index_tiptoe.py)")
    parser.add_argument("--output-json", help="Optional path to save structured JSON output")
    parser.add_argument("--index-path", help="FAISS index passed to the query script")
    parser.add_argument("--meta-path", help="Image metadata passed to the query script")
    parser.add_argument("--cluster-meta-path", help="Cluster metadata passed to the query script (tiptoe, average)")
    parser.add_argument("--umap-model-path", help="UMAP model passed to the query script (tiptoe)")

    args = parser.parse_args()
    path_args: List[str] = []
    for option in PATH_OPTIONS:
        value = getattr(args, option[2:].replace("-", "_"))
        if value is not None:
            path_args += [option, value]
    script_path = resolve_script_path(args.cmd)
    queries = load_queries(args.csv_path)
    results: List[Dict[str, Any]] = []

    for row in queries:
        query = row["query"]
        possible_categories = row["possible_categories"]
        print("\n=== QUERY ===")
        print(query)
        print("POSSIBLE_CATEGORIES:", possible_categories)

        output = run_query_command(query, args.k, args.encrypt_query, script_path, path_args)
        print("=== RESULT ===")
        print(output)

        results.append(
            {
                "query": query,
                "possible_categories": possible_categories,
                "command_output": output,
            }
        )

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nSaved batch results to: {args.output_json}")


if __name__ == "__main__":
    main()
