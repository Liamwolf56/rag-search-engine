#!/usr/bin/env python3
import argparse
import json
import string
import os
import pickle
import sys
import math
from collections import Counter
from nltk.stem import PorterStemmer

# Constants for BM25 tuning
BM25_K1 = 1.5
BM25_B = 0.75

class InvertedIndex:
    def __init__(self):
        self.index = {}  # token -> set(doc_ids)
        self.docmap = {} # doc_id -> movie_obj
        self.term_frequencies = {} # doc_id -> Counter({token: count})
        self.doc_lengths = {}      # doc_id -> total_tokens
        self.stemmer = PorterStemmer()
        self.translator = str.maketrans('', '', string.punctuation)
        
        try:
            with open("data/stopwords.txt", "r") as f:
                self.stop_words = set(f.read().splitlines())
        except FileNotFoundError:
            self.stop_words = set()

    def __add_document(self, doc_id, text):
        clean_text = text.translate(self.translator).lower()
        tokens = [
            self.stemmer.stem(t) for t in clean_text.split()
            if t and t not in self.stop_words
        ]
        
        # Track document length (total number of tokens)
        self.doc_lengths[doc_id] = len(tokens)
        
        if doc_id not in self.term_frequencies:
            self.term_frequencies[doc_id] = Counter()
            
        for token in tokens:
            if token not in self.index:
                self.index[token] = set()
            self.index[token].add(doc_id)
            self.term_frequencies[doc_id][token] += 1

    def build(self, movies_list):
        for movie in movies_list:
            doc_id = movie["id"]
            self.docmap[doc_id] = movie
            combined_text = f"{movie['title']} {movie['description']}"
            self.__add_document(doc_id, combined_text)

    def __get_avg_doc_length(self) -> float:
        if not self.doc_lengths:
            return 0.0
        return sum(self.doc_lengths.values()) / len(self.doc_lengths)

    def get_tf(self, doc_id, term):
        term_clean = term.translate(self.translator).lower()
        tokens = term_clean.split()
        if len(tokens) > 1:
            raise Exception("Multiple tokens provided to get_tf")
        if not tokens:
            return 0
        stemmed_term = self.stemmer.stem(tokens[0])
        doc_tf = self.term_frequencies.get(doc_id, Counter())
        return doc_tf.get(stemmed_term, 0)

    def get_bm25_tf(self, doc_id, term, k1=BM25_K1, b=BM25_B):
        tf = self.get_tf(doc_id, term)
        if tf == 0:
            return 0.0
        
        doc_length = self.doc_lengths.get(doc_id, 0)
        avg_doc_length = self.__get_avg_doc_length()
        
        # Document length normalization factor
        length_norm = (1 - b) + b * (doc_length / avg_doc_length)
        
        # Saturated and normalized TF
        return (tf * (k1 + 1)) / (tf + k1 * length_norm)

    def get_bm25_idf(self, term: str) -> float:
        term_clean = term.translate(self.translator).lower()
        tokens = term_clean.split()
        if not tokens:
            return 0.0
        stemmed_term = self.stemmer.stem(tokens[0])
        N = len(self.docmap)
        df = len(self.index.get(stemmed_term, set()))
        # BM25 specialized IDF formula
        return math.log((N - df + 0.5) / (df + 0.5) + 1)

    def bm25(self, doc_id, term):
        return self.get_bm25_tf(doc_id, term) * self.get_bm25_idf(term)

    def bm25_search(self, query, limit=5):
        query_clean = query.translate(self.translator).lower()
        query_tokens = [
            self.stemmer.stem(t) for t in query_clean.split() 
            if t and t not in self.stop_words
        ]
        
        scores = {}
        for token in query_tokens:
            doc_ids = self.index.get(token, set())
            for doc_id in doc_ids:
                if doc_id not in scores:
                    scores[doc_id] = 0.0
                scores[doc_id] += self.bm25(doc_id, token)
        
        # Sort by total BM25 score (descending)
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:limit]

    def save(self):
        if not os.path.exists("cache"):
            os.makedirs("cache")
        with open("cache/index.pkl", "wb") as f:
            pickle.dump(self.index, f)
        with open("cache/docmap.pkl", "wb") as f:
            pickle.dump(self.docmap, f)
        with open("cache/term_frequencies.pkl", "wb") as f:
            pickle.dump(self.term_frequencies, f)
        with open("cache/doc_lengths.pkl", "wb") as f:
            pickle.dump(self.doc_lengths, f)

    def load(self):
        with open("cache/index.pkl", "rb") as f:
            self.index = pickle.load(f)
        with open("cache/docmap.pkl", "rb") as f:
            self.docmap = pickle.load(f)
        with open("cache/term_frequencies.pkl", "rb") as f:
            self.term_frequencies = pickle.load(f)
        with open("cache/doc_lengths.pkl", "rb") as f:
            self.doc_lengths = pickle.load(f)

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command")

    # Command Parsers
    subparsers.add_parser("build")
    
    search_parser = subparsers.add_parser("bm25search")
    search_parser.add_argument("query", type=str)
    search_parser.add_argument("--limit", type=int, default=5)

    tf_parser = subparsers.add_parser("bm25tf")
    tf_parser.add_argument("doc_id", type=int)
    tf_parser.add_argument("term", type=str)

    args = parser.parse_args()

    match args.command:
        case "build":
            with open("data/movies.json", "r") as f:
                data = json.load(f)
            ii = InvertedIndex()
            ii.build(data["movies"])
            ii.save()
            print("Index and metadata built successfully.")

        case "bm25tf":
            ii = InvertedIndex()
            ii.load()
            score = ii.get_bm25_tf(args.doc_id, args.term)
            print(f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {score:.2f}")

        case "bm25search":
            ii = InvertedIndex()
            ii.load()
            results = ii.bm25_search(args.query, args.limit)
            for i, (doc_id, score) in enumerate(results, 1):
                movie = ii.docmap[doc_id]
                print(f"{i}. ({doc_id}) {movie['title']} - Score: {score:.2f}")

        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
