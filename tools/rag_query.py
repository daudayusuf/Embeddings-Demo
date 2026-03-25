"""
rag_query.py — End-to-end RAG: embed query → search Pinecone → LLM answer via OpenRouter.

Usage:
    python tools/rag_query.py --query "What do my images show?" --top-k 5 --index-name multimodal-embeddings --output .tmp/rag.json
    python tools/rag_query.py --query "Summarize my videos" --top-k 3 --model anthropic/claude-sonnet-4 --output .tmp/rag.json
"""

import argparse
import json
import os
import sys

from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI
from pinecone import Pinecone

load_dotenv()

DEFAULT_MODEL = "anthropic/claude-sonnet-4"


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


def build_context(matches):
    """Build a context string from Pinecone results."""
    parts = []
    for i, match in enumerate(matches, 1):
        meta = match.metadata
        modality = meta.get("modality", "unknown")
        source = meta.get("source", "unknown")
        preview = meta.get("text_preview", "")
        score = match.score

        entry = f"[{i}] Type: {modality} | Source: {source} | Relevance: {score:.4f}"
        if preview:
            entry += f"\n    Content: {preview}"
        parts.append(entry)

    return "\n\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description="RAG query: embed → retrieve → generate answer")
    parser.add_argument("--query", required=True, help="The question to answer")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to retrieve (default: 5)")
    parser.add_argument("--index-name", required=True, help="Pinecone index name")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"OpenRouter model (default: {DEFAULT_MODEL})")
    parser.add_argument("--filter", help="Pinecone metadata filter as JSON string")
    parser.add_argument("--output", required=True, help="Output JSON file path")
    parser.add_argument("--dimension", type=int, default=768, help="Embedding dimension (default: 768)")
    args = parser.parse_args()

    # Validate keys
    gemini_key = os.getenv("GEMINI_API_KEY")
    pinecone_key = os.getenv("PINECONE_API_KEY")
    openrouter_key = os.getenv("OPENROUTER_API_KEY")

    missing = []
    if not gemini_key: missing.append("GEMINI_API_KEY")
    if not pinecone_key: missing.append("PINECONE_API_KEY")
    if not openrouter_key: missing.append("OPENROUTER_API_KEY")
    if missing:
        print(f"ERROR: Missing keys in .env: {', '.join(missing)}")
        sys.exit(1)

    # Step 1: Embed query
    print(f"Step 1: Embedding query...")
    gemini_client = genai.Client(api_key=gemini_key)
    query_vector = embed_query(gemini_client, args.query, args.dimension)

    # Step 2: Search Pinecone
    print(f"Step 2: Searching Pinecone (top {args.top_k})...")
    pc = Pinecone(api_key=pinecone_key)
    index = pc.Index(args.index_name)

    query_kwargs = {
        "vector": query_vector,
        "top_k": args.top_k,
        "include_metadata": True,
    }
    if args.filter:
        query_kwargs["filter"] = json.loads(args.filter)

    results = index.query(**query_kwargs)

    if not results.matches:
        print("  No matching results found in Pinecone.")
        output = {
            "query": args.query,
            "model": args.model,
            "answer": "No relevant content was found in the knowledge base.",
            "sources": [],
        }
    else:
        context = build_context(results.matches)
        print(f"  Found {len(results.matches)} results. Generating answer...")

        # Step 3: Generate answer via OpenRouter
        print(f"Step 3: Generating answer via {args.model}...")
        llm = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=openrouter_key,
        )

        system_prompt = (
            "You are a helpful assistant answering questions based on retrieved content from a "
            "multimodal knowledge base containing text, images, and videos. Use the provided context "
            "to answer the user's question. Reference the source numbers [1], [2], etc. when citing. "
            "If the context doesn't contain enough information, say so honestly."
        )

        response = llm.chat.completions.create(
            model=args.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context from knowledge base:\n\n{context}\n\nQuestion: {args.query}"},
            ],
        )

        answer = response.choices[0].message.content

        sources = []
        for match in results.matches:
            sources.append({
                "id": match.id,
                "score": match.score,
                "modality": match.metadata.get("modality"),
                "source": match.metadata.get("source"),
            })

        output = {
            "query": args.query,
            "model": args.model,
            "answer": answer,
            "sources": sources,
        }

    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nAnswer saved to {args.output}")
    print(f"\n--- Answer ---\n{output['answer']}\n")


if __name__ == "__main__":
    main()
