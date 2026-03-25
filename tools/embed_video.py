"""
embed_video.py — Generate embeddings for video files using Gemini File API.

Usage:
    python tools/embed_video.py --input-file clip.mp4 --output .tmp/emb_video.json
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

SUPPORTED_FORMATS = {".mp4": "video/mp4", ".mov": "video/quicktime"}
MAX_DURATION_SECONDS = 120


def main():
    parser = argparse.ArgumentParser(description="Generate video embeddings via Gemini")
    parser.add_argument("--input-file", required=True, help="Video file path (MP4 or MOV)")
    parser.add_argument("--output", required=True, help="Output JSON file path")
    parser.add_argument("--task-type", default="RETRIEVAL_DOCUMENT", help="Embedding task type")
    parser.add_argument("--dimension", type=int, default=768, help="Output dimensionality (default: 768)")
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY not set in .env")
        sys.exit(1)

    # Validate file
    path = Path(args.input_file)
    if not path.exists():
        print(f"ERROR: File not found: {args.input_file}")
        sys.exit(1)

    ext = path.suffix.lower()
    if ext not in SUPPORTED_FORMATS:
        print(f"ERROR: Unsupported format '{ext}'. Supported: {list(SUPPORTED_FORMATS.keys())}")
        sys.exit(1)

    mime_type = SUPPORTED_FORMATS[ext]

    # Check duration with ffprobe if available
    duration_seconds = None
    try:
        import subprocess
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            duration_seconds = float(result.stdout.strip())
            if duration_seconds > MAX_DURATION_SECONDS:
                print(f"ERROR: Video is {duration_seconds:.1f}s, max allowed is {MAX_DURATION_SECONDS}s")
                sys.exit(1)
            print(f"Video duration: {duration_seconds:.1f}s")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("  Note: ffprobe not found, skipping duration check. Gemini will reject videos > 120s.")

    client = genai.Client(api_key=api_key)

    # Upload video to Gemini File API
    print(f"Uploading {path.name} to Gemini File API...")
    video_file = client.files.upload(file=str(path))
    print(f"  Upload complete. Processing...")

    # Poll until processing is done
    while video_file.state.name == "PROCESSING":
        time.sleep(3)
        video_file = client.files.get(name=video_file.name)
        print(f"  State: {video_file.state.name}")

    if video_file.state.name == "FAILED":
        print(f"ERROR: Video processing failed: {video_file.state}")
        sys.exit(1)

    print(f"  Processing complete. Generating embedding...")

    # Generate embedding using the uploaded file reference
    try:
        result = client.models.embed_content(
            model="gemini-embedding-2-preview",
            contents=types.Content(
                parts=[types.Part(file_data=types.FileData(
                    file_uri=video_file.uri,
                    mime_type=mime_type,
                ))]
            ),
            config=types.EmbedContentConfig(
                task_type=args.task_type,
                output_dimensionality=args.dimension,
            ),
        )
        embedding = result.embeddings[0].values
    except Exception as e:
        print(f"ERROR: Embedding generation failed: {e}")
        sys.exit(1)

    output_data = {
        "id": str(uuid.uuid4()),
        "source": str(path),
        "modality": "video",
        "task_type": args.task_type,
        "text_preview": f"Video: {path.name}",
        "embedding": embedding,
        "dimension": args.dimension,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if duration_seconds is not None:
        output_data["duration_seconds"] = duration_seconds

    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print(f"Embedding saved to {args.output} (id={output_data['id']})")


if __name__ == "__main__":
    main()
