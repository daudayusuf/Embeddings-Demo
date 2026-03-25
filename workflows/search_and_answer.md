# Search and Answer Workflow

## Objective

Query the multimodal knowledge base and optionally generate an LLM-powered answer using RAG.

## Inputs Required

| Input | Required | Notes |
|-------|----------|-------|
| Query text | Yes | User's question or search terms |
| `.env` with all 3 API keys | Yes for RAG | GEMINI + PINECONE + OPENROUTER |

## Steps

### Step 1 — Simple Search (no LLM)

Use this when the user just wants to find similar content:

```bash
python tools/query_pinecone.py --query-text "your search query" --top-k 5 --index-name multimodal-embeddings --output .tmp/results.json
```

**Optional filters:**
```bash
# Only search images
python tools/query_pinecone.py --query-text "sunset" --filter '{"modality": "image"}' --top-k 5 --index-name multimodal-embeddings --output .tmp/results.json

# Only search text
python tools/query_pinecone.py --query-text "machine learning" --filter '{"modality": "text"}' --top-k 5 --index-name multimodal-embeddings --output .tmp/results.json
```

Present results to the user with scores and source metadata.

### Step 2 — RAG Query (with LLM answer)

Use this when the user wants a synthesized answer:

```bash
python tools/rag_query.py --query "What content do I have about X?" --top-k 5 --index-name multimodal-embeddings --output .tmp/rag_response.json
```

**Custom model:**
```bash
python tools/rag_query.py --query "Summarize my videos" --model anthropic/claude-sonnet-4 --top-k 5 --index-name multimodal-embeddings --output .tmp/rag_response.json
```

Present the synthesized answer and list of supporting sources.

## Edge Cases

- **No results above reasonable similarity:** Warn user the knowledge base may not contain relevant content
- **Cross-modal search:** Works automatically — a text query finds similar images/videos because Gemini maps all modalities to a unified embedding space
- **Empty knowledge base:** Query returns no matches — prompt user to ingest content first

## Lessons Learned

_(Update this section as issues are encountered)_
