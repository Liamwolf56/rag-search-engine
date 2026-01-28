import json
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer, util

class MultimodalSearch:
    def __init__(self, documents, model_name="clip-ViT-B-32"):
        self.model = SentenceTransformer(model_name)
        self.documents = documents
        
        # Combine title and description for a richer text embedding
        self.texts = [f"{doc['title']}: {doc['description']}" for doc in documents]
        
        # Generate text embeddings for the database
        self.text_embeddings = self.model.encode(self.texts, show_progress_bar=True)

    def search_with_image(self, image_path):
        # Load and embed the query image
        img = Image.open(image_path)
        image_embedding = self.model.encode([img])[0]

        # Calculate cosine similarity between the image and all movie texts
        similarities = util.cos_sim(image_embedding, self.text_embeddings)[0]

        results = []
        for i, doc in enumerate(self.documents):
            results.append({
                "title": doc["title"],
                "description": doc["description"],
                "similarity": float(similarities[i])
            })

        # Sort by similarity score descending
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:5]

def verify_image_embedding(image_path):
    searcher = MultimodalSearch([])
    img = Image.open(image_path)
    embedding = searcher.model.encode([img])[0]
    print(f"Embedding shape: {embedding.shape[0]} dimensions")

def image_search_command(image_path):
    with open("data/movies.json", "r") as f:
        data = json.load(f)
    
    # Handle both list and dict-wrapped JSON structures
    movies = data if isinstance(data, list) else data.get("movies", [])
    
    searcher = MultimodalSearch(movies)
    return searcher.search_with_image(image_path)
