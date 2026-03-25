"""
upsert_pinecone.py — Upsert embedding JSON files into Pinecone.

Usage:
    python tools/upsert_pinecone.py --input .tmp/emb_text.json --index-name multimodal-embeddings
    python tools/upsert_pinecone.py --input-dir .tmp/ --pattern "emb_*.json" --index-name multimodal-embeddings
"""

import argparse
import glob
import json
import os
import sys

from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()

BATCH_SIZE = 100


def load_entries(filepath):
    """Load embedding entries from a JSON file. Handles single objects or arrays."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    return [data]


def build_vectors(entries):
    """Convert embedding entries to Pinecone vector format."""
    vectors = []
    for entry in entries:
        metadata = {
            "source": entry.get("source", "unknown"),
            "modality": entry.get("modality", "unknown"),
            "text_preview": entry.get("text_preview", ""),
            "created_at": entry.get("created_at", ""),
        }
        if "duration_seconds" in entry:
            metadata["duration_seconds"] = entry["duration_seconds"]
        vectors.append({
            "id": entry["id"],
            "values": entry["embedding"],
            "metadata": metadata,
        })
    return vectors


def main():
    parser = argparse.ArgumentParser(description="Upsert embeddings into Pinecone")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", help="Path to a single embedding JSON file")
    group.add_argument("--input-dir", help="Directory containing embedding JSON files")
    parser.add_argument("--pattern", default="emb_*.json", help="Glob pattern for --input-dir (default: emb_*.json)")
    parser.add_argument("--index-name", required=True, help="Pinecone index name")
    args = parser.parse_args()

    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        print("ERROR: PINECONE_API_KEY not set in .env")
        sys.exit(1)

    pc = Pinecone(api_key=api_key)
    index = pc.Index(args.index_name)

    # Collect files
    if args.input:
        files = [args.input]
    else:
        search_pattern = os.path.join(args.input_dir, args.pattern)
        files = glob.glob(search_pattern)
        if not files:
            print(f"No files matched pattern: {search_pattern}")
            sys.exit(1)

    # Load all entries
    all_entries = []
    for filepath in files:
        entries = load_entries(filepath)
        all_entries.extend(entries)
        print(f"  Loaded {len(entries)} entry(ies) from {filepath}")

    if not all_entries:
        print("No entries to upsert.")
        sys.exit(0)

    # Build vectors and upsert in batches
    vectors = build_vectors(all_entries)
    total_upserted = 0

    for i in range(0, len(vectors), BATCH_SIZE):
        batch = vectors[i:i + BATCH_SIZE]
        index.upsert(vectors=batch)
        total_upserted += len(batch)
        print(f"  Upserted batch {i // BATCH_SIZE + 1} ({len(batch)} vectors)")

    print(f"\nTotal upserted: {total_upserted} vectors into '{args.index_name}'")


if __name__ == "__main__":
    main()
