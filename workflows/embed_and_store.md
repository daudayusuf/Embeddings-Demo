# Embed and Store Workflow

## Objective

Ingest text, image, or video content into the Pinecone multimodal vector database using Gemini embeddings.

## Inputs Required

| Input | Required | Notes |
|-------|----------|-------|
| Content files (text/image/video) | Yes | User-specified path |
| `.env` with GEMINI_API_KEY, PINECONE_API_KEY | Yes | Project root |
| Pinecone index | Yes | Run `init_pinecone.py` if first time |

## Pre-flight Checks

1. Confirm `.env` has `GEMINI_API_KEY` and `PINECONE_API_KEY`
2. Confirm Pinecone index exists — if not: `python tools/init_pinecone.py --index-name multimodal-embeddings --dimension 768`
3. Confirm `.tmp/` directory exists

## Steps

### Step 1 — Identify Content Type

Determine modality from file extension or user description:
- `.txt`, `.md`, `.csv`, inline text → **text**
- `.png`, `.jpg`, `.jpeg`, `.gif`, `.webp` → **image**
- `.mp4`, `.mov` → **video**

### Step 2 — Generate Embeddings

Run the appropriate tool based on modality:

**Text:**
```bash
python tools/embed_text.py --input "Your text here" --output .tmp/emb_text_001.json
python tools/embed_text.py --input-file path/to/file.txt --output .tmp/emb_text_001.json
```

**Image (one or more):**
```bash
python tools/embed_image.py --input-files path/to/img1.png path/to/img2.jpg --output .tmp/emb_images.json
```

**Video:**
```bash
python tools/embed_video.py --input-file path/to/clip.mp4 --output .tmp/emb_video_001.json
```

### Step 3 — Upsert to Pinecone

```bash
python tools/upsert_pinecone.py --input .tmp/emb_text_001.json --index-name multimodal-embeddings
```

Or bulk upsert all embeddings:
```bash
python tools/upsert_pinecone.py --input-dir .tmp/ --pattern "emb_*.json" --index-name multimodal-embeddings
```

### Step 4 — Verify

Confirm the upsert count matches the number of embeddings generated. Report results to the user.

## Edge Cases

- **Video over 120 seconds:** Tool rejects with error (Gemini limit)
- **More than 6 images:** Tool handles batching automatically
- **Rate limits:** Tools retry with exponential backoff (max 3 attempts)
- **Empty text:** Tool rejects with error
- **Unsupported format:** Tool prints supported formats and exits

## Lessons Learned

_(Update this section as issues are encountered)_
