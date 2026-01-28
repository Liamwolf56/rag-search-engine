import re

class HybridSearch:
    def __init__(self, documents):
        self.documents = documents

    def keyword_search(self, query):
        # Focus on the actual search terms
        stop_words = {"the", "a", "an", "in", "on", "at", "with", "about", "movie"}
        query_words = [w.lower() for w in re.findall(r'\w+', query) if w.lower() not in stop_words]
        
        scores = []
        for doc in self.documents:
            title = doc.get("title", "").lower()
            desc = doc.get("description", "").lower()
            text = f"{title} {desc}"
            
            score = 0
            for word in query_words:
                if word in text:
                    score += 100
                    if word in title:
                        score += 500  # Title matches are king
            
            if score > 0:
                scores.append((score, doc))
        
        return sorted(scores, key=lambda x: x[0], reverse=True)

    def rrf_search(self, query, limit=5, k=60):
        ranked_docs = self.keyword_search(query)
        # For this simple implementation, RRF is essentially our keyword rank
        return [item[1] for item in ranked_docs[:limit]]
