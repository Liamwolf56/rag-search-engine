import argparse
import json
import os
import sys

# Path setup
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)

from lib.hybrid_search import HybridSearch

def run_evaluation(limit):
    movies_path = os.path.join(project_root, "data", "movies.json")
    queries_path = os.path.join(project_root, "data", "golden_dataset.json")

    with open(movies_path, "r") as f:
        movies_data = json.load(f)
    with open(queries_path, "r") as f:
        eval_data = json.load(f)

    # Normalize movies_data: Ensure search engine gets a list of movie dicts
    if isinstance(movies_data, dict) and "movies" in movies_data:
        movies = movies_data["movies"]
    elif isinstance(movies_data, dict):
        movies = []
        for title, meta in movies_data.items():
            doc = meta if isinstance(meta, dict) else {"description": str(meta)}
            doc["title"] = title
            movies.append(doc)
    else:
        movies = movies_data

    search_engine = HybridSearch(movies)
    print(f"k={limit}\n")

    dataset = eval_data.get("test_cases", [])

    for item in dataset:
        query = item.get("query")
        relevant_titles = item.get("relevant_docs", [])
        
        if not query:
            continue

        # Perform the search
        results = search_engine.rrf_search(query, limit=limit)
        
        # FIX: Extract titles specifically from the search results
        retrieved_titles = []
        for res in results:
            if isinstance(res, dict):
                # Try to get the title, fall back to the whole dict if needed
                retrieved_titles.append(res.get("title", str(res)))
            else:
                retrieved_titles.append(str(res))

        # Metric Calculations
        rel_set = set(relevant_titles)
        ret_set = set(retrieved_titles)
        hits = rel_set.intersection(ret_set)

        precision = len(hits) / limit if limit > 0 else 0
        recall = len(hits) / len(rel_set) if len(rel_set) > 0 else 0
        
        # F1 Score = 2 * (P * R) / (P + R)
        f1_score = 0.0
        if (precision + recall) > 0:
            f1_score = 2 * (precision * recall) / (precision + recall)

        print(f"- Query: {query}")
        print(f"  - Precision@{limit}: {precision:.4f}")
        print(f"  - Recall@{limit}: {recall:.4f}")
        print(f"  - F1 Score: {f1_score:.4f}")
        print(f"  - Retrieved: {', '.join(retrieved_titles)}")
        print(f"  - Relevant: {', '.join(relevant_titles)}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    run_evaluation(args.limit)
