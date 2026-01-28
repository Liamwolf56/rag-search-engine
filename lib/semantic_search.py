import os
import json
import re
import numpy as np
from sentence_transformers import SentenceTransformer

def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)

def semantic_chunk(text, max_chunk_size=4, overlap=0):
    text = text.strip()
    if not text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) == 1 and not re.search(r"[.!?]$", sentences[0]):
        sentences = [sentences[0].strip()]
    else:
        sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return []

    chunks = []
    i = 0
    while i < len(sentences):
        chunk_slice = sentences[i : i + max_chunk_size]
        chunks.append(" ".join(chunk_slice))
        step = max_chunk_size - overlap
        if step <= 0:
            break
        i += step
        if i < len(sentences) and i + max_chunk_size > len(sentences):
            final_slice = sentences[i:]
            chunks.append(" ".join(final_slice))
            break
    return chunks

class SemanticSearch:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.embeddings = None
        self.documents = None
        self.document_map = {}

    def generate_embedding(self, text):
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")
        return self.model.encode([text.strip()])[0]

class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None

    def build_chunk_embeddings(self, documents):
        self.documents = documents
        self.document_map = {doc['id']: doc for doc in documents}

        all_chunks = []
        chunk_metadata = []

        for doc in documents:
            desc = doc.get("description") or doc.get("document") or ""
            if not desc.strip():
                # Even if no description, embed the title so it's searchable
                desc = "No description available."

            doc_chunks = semantic_chunk(desc, max_chunk_size=4, overlap=1)
            for chunk_idx, chunk_text in enumerate(doc_chunks):
                # Prepend title to every chunk to make it highly relevant to the movie name
                all_chunks.append(f"{doc['title']}: {chunk_text}")
                chunk_metadata.append({
                    "movie_id": doc['id'],
                    "chunk_idx": chunk_idx
                })

        print(f"Generating {len(all_chunks)} chunked embeddings...")
        self.chunk_embeddings = self.model.encode(all_chunks, show_progress_bar=True)
        self.chunk_metadata = chunk_metadata

        os.makedirs("cache", exist_ok=True)
        np.save("cache/chunk_embeddings.npy", self.chunk_embeddings)
        with open("cache/chunk_metadata.json", "w") as f:
            json.dump(chunk_metadata, f)
        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents):
        self.documents = documents
        self.document_map = {doc['id']: doc for doc in documents}
        emb_path = "cache/chunk_embeddings.npy"
        meta_path = "cache/chunk_metadata.json"

        if os.path.exists(emb_path) and os.path.exists(meta_path):
            self.chunk_embeddings = np.load(emb_path)
            with open(meta_path, "r") as f:
                self.chunk_metadata = json.load(f)
            return self.chunk_embeddings

        return self.build_chunk_embeddings(documents)

    def search_chunks(self, query, limit=10):
        query_vec = self.generate_embedding(query)
        movie_scores = {}

        for i, chunk_vec in enumerate(self.chunk_embeddings):
            score = cosine_similarity(query_vec, chunk_vec)
            m_id = self.chunk_metadata[i]["movie_id"]

            if m_id not in movie_scores or score > movie_scores[m_id]:
                movie_scores[m_id] = score

        sorted_movies = sorted(movie_scores.items(), key=lambda x: x[1], reverse=True)
        results = []
        for m_id, score in sorted_movies[:limit]:
            doc = self.document_map[m_id]
            results.append({
                "id": m_id,
                "title": doc["title"],
                "document": doc.get("description") or doc.get("document") or "",
                "score": float(score)
            })
        return results
