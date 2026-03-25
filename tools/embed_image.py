"""
embed_image.py — Generate embeddings for image files using Gemini.

Usage:
    python tools/embed_image.py --input-files image1.png image2.jpg --output .tmp/emb_images.json
"""

import argparse
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MIME_MAP = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
MAX_IMAGES_PER_REQUEST = 6


def embed_image(client, image_path, task_type="RETRIEVAL_DOCUMENT", dimension=768, max_retries=3):
    """Generate an embedding for a single image file."""
    path = Path(image_path)
    ext = path.suffix.lower()
    mime_type = MIME_MAP.get(ext)
    if not mime_type:
        raise ValueError(f"Unsupported image format: {ext}. Supported: {list(MIME_MAP.keys())}")

    img_bytes = path.read_bytes()
    part = types.Part(inline_data=types.Blob(mime_type=mime_type, data=img_bytes))

    for attempt in range(max_retries):
        try:
            result = client.models.embed_content(
                model="gemini-embedding-2-preview",
                contents=types.Content(parts=[part]),
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=dimension,
                ),
            )
            return result.embeddings[0].values
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 5 * (attempt + 1)
                print(f"  Retry {attempt + 1}/{max_retries} for {path.name}: {e}. Waiting {wait}s...")
                time.sleep(wait)
            else:
                raise


def main():
    parser = argparse.ArgumentParser(description="Generate image embeddings via Gemini")
    parser.add_argument("--input-files", nargs="+", required=True, help="Image file paths")
    parser.add_argument("--output", required=True, help="Output JSON file path")
    parser.add_argument("--task-type", default="RETRIEVAL_DOCUMENT", help="Embedding task type")
    parser.add_argument("--dimension", type=int, default=768, help="Output dimensionality (default: 768)")
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY not set in .env")
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    results = []
    for i, filepath in enumerate(args.input_files, 1):
        if not os.path.exists(filepath):
            print(f"  WARNING: File not found, skipping: {filepath}")
            continue

        print(f"Embedding image {i}/{len(args.input_files)}: {filepath}")
        embedding = embed_image(client, filepath, args.task_type, args.dimension)

        results.append({
            "id": str(uuid.uuid4()),
            "source": filepath,
            "modality": "image",
            "task_type": args.task_type,
            "text_preview": f"Image: {os.path.basename(filepath)}",
            "embedding": embedding,
            "dimension": args.dimension,
            "created_at": datetime.now(timezone.utc).isoformat(),
        })

    if not results:
        print("ERROR: No images were embedded.")
        sys.exit(1)

    # Write single object if one image, array if multiple
    output_data = results[0] if len(results) == 1 else results

    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print(f"\n{len(results)} embedding(s) saved to {args.output}")


if __name__ == "__main__":
    main()
