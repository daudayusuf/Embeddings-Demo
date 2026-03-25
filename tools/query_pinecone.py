"""
query_pinecone.py — Search Pinecone for similar vectors.

Usage:
    python tools/query_pinecone.py --query-text "a sunset over the ocean" --top-k 5 --index-name multimodal-embeddings --output .tmp/results.json
    python tools/query_pinecone.py --input .tmp/query_emb.json --top-k 5 --index-name multimodal-embeddings --output .tmp/results.json
    python tools/query_pinecone.py --query-text "cats" --top-k 5 --filter '{"modality": "image"}' --index-name multimodal-embeddings --output .tmp/results.json
"""

import argparse
import json
import os
import sys

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pinecone import Pinecone

load_dotenv()


def embed_query(client, text, dimension=768):
    """Embed a query string using RETRIEVAL_QUERY task type."""
    result = client.models.embed_content(
        model="gemini-embedding-2-preview",
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=dimension,
        ),
    )
    return result.embeddings[0].values


def main():
    parser = argparse.ArgumentParser(description="Query Pinecone for similar vectors")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--query-text", help="Text query to embed and search")
    group.add_argument("--input", help="Path to an embedding JSON file to use as query vector")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results (default: 5)")
    parser.add_argument("--index-name", required=True, help="Pinecone index name")
    parser.add_argument("--filter", help="Metadata filter as JSON string, e.g. '{\"modality\": \"image\"}'")
    parser.add_argument("--output", required=True, help="Output JSON file path")
    parser.add_argument("--dimension", type=int, default=768, help="Embedding dimension (default: 768)")
    args = parser.parse_args()

    pinecone_key = os.getenv("PINECONE_API_KEY")
    if not pinecone_key:
        print("ERROR: PINECONE_API_KEY not set in .env")
        sys.exit(1)

    # Get query vector
    if args.query_text:
        gemini_key = os.getenv("GEMINI_API_KEY")
        if not gemini_key:
            print("ERROR: GEMINI_API_KEY not set in .env")
            sys.exit(1)
        client = genai.Client(api_key=gemini_key)
        print(f"Embedding query: \"{args.query_text[:80]}...\"" if len(args.query_text) > 80 else f"Embedding query: \"{args.query_text}\"")
        query_vector = embed_query(client, args.query_text, args.dimension)
        query_label = args.query_text
    else:
        with open(args.input, "r", encoding="utf-8") as f:
            data = json.load(f)
        query_vector = data["embedding"]
        query_label = data.get("text_preview", data.get("source", "vector_input"))

    # Query Pinecone
    pc = Pinecone(api_key=pinecone_key)
    index = pc.Index(args.index_name)

    query_kwargs = {
        "vector": query_vector,
        "top_k": args.top_k,
        "include_metadata": True,
    }
    if args.filter:
        query_kwargs["filter"] = json.loads(args.filter)

    print(f"Searching '{args.index_name}' for top {args.top_k} results...")
    results = index.query(**query_kwargs)

    # Format output
    output = {
        "query": query_label,
        "top_k": args.top_k,
        "results": [],
    }
    for match in results.matches:
        output["results"].append({
            "id": match.id,
            "score": match.score,
            "metadata": match.metadata,
        })

    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to {args.output}")
    for i, r in enumerate(output["results"], 1):
        mod = r["metadata"].get("modality", "?")
        src = r["metadata"].get("source", "?")
        print(f"  {i}. [{mod}] {src} (score: {r['score']:.4f})")


if __name__ == "__main__":
    main()
