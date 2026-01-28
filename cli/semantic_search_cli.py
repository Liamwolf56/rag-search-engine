#!/usr/bin/env python3
import argparse
import json
import sys
from lib.semantic_search import (
    verify_model, embed_text, semantic_chunk, 
    ChunkedSemanticSearch
)

def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ... (existing verify and embed_text commands) ...
    subparsers.add_parser("verify")
    et = subparsers.add_parser("embed_text")
    et.add_argument("text")

    # Command: semantic_chunk
    sc = subparsers.add_parser("semantic_chunk")
    sc.add_argument("text")
    sc.add_argument("--max-chunk-size", type=int, default=4)
    sc.add_argument("--overlap", type=int, default=0)

    # Command: embed_chunks
    subparsers.add_parser("embed_chunks")

    # Command: search_chunked
    sch = subparsers.add_parser("search_chunked")
    sch.add_argument("query")
    sch.add_argument("--limit", type=int, default=5)

    args = parser.parse_args()

    match args.command:
        case "semantic_chunk":
            print(f"Semantically chunking {len(args.text)} characters")
            chunks = semantic_chunk(args.text, args.max_chunk_size, args.overlap)
            for i, chunk in enumerate(chunks, 1):
                print(f"{i}. {chunk}")

        case "embed_chunks":
            with open("data/movies.json", "r") as f:
                movies = json.load(f)["movies"]
            css = ChunkedSemanticSearch()
            embeddings = css.load_or_create_chunk_embeddings(movies)
            print(f"Generated {len(embeddings)} chunked embeddings")

        case "search_chunked":
            with open("data/movies.json", "r") as f:
                movies = json.load(f)["movies"]
            css = ChunkedSemanticSearch()
            css.load_or_create_chunk_embeddings(movies)
            results = css.search_chunks(args.query, args.limit)
            for i, res in enumerate(results, 1):
                print(f"\n{i}. {res['title']} (score: {res['score']:.4f})")
                print(f"   {res['document'][:100]}...")

        case "verify":
            verify_model()
        case "embed_text":
            embed_text(args.text)
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
