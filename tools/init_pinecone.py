"""
init_pinecone.py — One-time Pinecone index creation for multimodal embeddings.

Usage:
    python tools/init_pinecone.py --index-name multimodal-embeddings --dimension 768
    python tools/init_pinecone.py --index-name multimodal-embeddings --dimension 768 --metric cosine
"""

import argparse
import os
import sys
import time

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Create a Pinecone index for multimodal embeddings")
    parser.add_argument("--index-name", required=True, help="Name of the Pinecone index")
    parser.add_argument("--dimension", type=int, default=768, help="Embedding dimension (default: 768)")
    parser.add_argument("--metric", default="cosine", choices=["cosine", "euclidean", "dotproduct"],
                        help="Distance metric (default: cosine)")
    args = parser.parse_args()

    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        print("ERROR: PINECONE_API_KEY not set in .env")
        sys.exit(1)

    pc = Pinecone(api_key=api_key)

    existing = [idx.name for idx in pc.list_indexes()]
    if args.index_name in existing:
        print(f"Index '{args.index_name}' already exists. Skipping creation.")
    else:
        print(f"Creating index '{args.index_name}' (dim={args.dimension}, metric={args.metric})...")
        pc.create_index(
            name=args.index_name,
            dimension=args.dimension,
            metric=args.metric,
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        # Wait for index to be ready
        while not pc.describe_index(args.index_name).status.get("ready"):
            print("  Waiting for index to be ready...")
            time.sleep(2)
        print("Index created successfully.")

    desc = pc.describe_index(args.index_name)
    print(f"\nIndex details:")
    print(f"  Name:      {desc.name}")
    print(f"  Dimension: {desc.dimension}")
    print(f"  Metric:    {desc.metric}")
    print(f"  Status:    {desc.status}")


if __name__ == "__main__":
    main()
