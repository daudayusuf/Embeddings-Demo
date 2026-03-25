"""
embed_text.py — Generate embeddings for text content using Gemini.

Usage:
    python tools/embed_text.py --input "Some text to embed" --output .tmp/emb_text.json
    python tools/embed_text.py --input-file docs/article.txt --output .tmp/emb_text.json
    python tools/embed_text.py --input "query text" --task-type RETRIEVAL_QUERY --output .tmp/query_emb.json
"""

import argparse
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

VALID_TASK_TYPES = [
    "RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY", "SEMANTIC_SIMILARITY",
    "CLASSIFICATION", "CLUSTERING", "QUESTION_ANSWERING",
    "FACT_VERIFICATION", "CODE_RETRIEVAL_QUERY",
]


def embed_text(client, text, task_type="RETRIEVAL_DOCUMENT", dimension=768, max_retries=3):
    """Generate an embedding for the given text. Returns the embedding list."""
    for attempt in range(max_retries):
        try:
            result = client.models.embed_content(
                model="gemini-embedding-2-preview",
                contents=text,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=dimension,
                ),
            )
            return result.embeddings[0].values
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 5 * (attempt + 1)
                print(f"  Retry {attempt + 1}/{max_retries} after error: {e}. Waiting {wait}s...")
                time.sleep(wait)
            else:
                raise


def main():
    parser = argparse.ArgumentParser(description="Generate text embeddings via Gemini")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", help="Inline text to embed")
    group.add_argument("--input-file", help="Path to a text file to embed")
    parser.add_argument("--output", required=True, help="Output JSON file path")
    parser.add_argument("--task-type", default="RETRIEVAL_DOCUMENT", choices=VALID_TASK_TYPES,
                        help="Embedding task type (default: RETRIEVAL_DOCUMENT)")
    parser.add_argument("--dimension", type=int, default=768, help="Output dimensionality (default: 768)")
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY not set in .env")
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    if args.input_file:
        with open(args.input_file, "r", encoding="utf-8") as f:
            text = f.read()
        source = args.input_file
    else:
        text = args.input
        source = "inline_text"

    if not text.strip():
        print("ERROR: Input text is empty")
        sys.exit(1)

    print(f"Embedding text ({len(text)} chars, task={args.task_type}, dim={args.dimension})...")
    embedding = embed_text(client, text, args.task_type, args.dimension)

    result = {
        "id": str(uuid.uuid4()),
        "source": source,
        "modality": "text",
        "task_type": args.task_type,
        "text_preview": text[:200],
        "embedding": embedding,
        "dimension": args.dimension,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Embedding saved to {args.output} (id={result['id']})")


if __name__ == "__main__":
    main()
