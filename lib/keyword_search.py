import os, pickle, math, re

class InvertedIndex:
    def __init__(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.index_path = os.path.join(root, "cache", "index.pkl")
        self.index, self.doc_lengths, self.doc_map, self.avg_dl = {}, {}, {}, 0

    def _tokenize(self, text):
        return re.findall(r"\w+", text.lower())

    def build(self, documents):
        total_tokens = 0
        self.index = {}
        self.doc_lengths = {}
        self.doc_map = {}

        for doc in documents:
            d_id = doc["id"]
            # CRITICAL FIX: Index Title AND Description so names like 'Anjali' are found
            title = doc.get("title") or ""
            desc = doc.get("description") or doc.get("text") or doc.get("document") or ""
            content = f"{title} {desc}"
            
            tokens = self._tokenize(content)

            self.doc_lengths[d_id] = len(tokens)
            self.doc_map[d_id] = doc
            total_tokens += len(tokens)

            for t in tokens:
                if t not in self.index:
                    self.index[t] = {}
                self.index[t][d_id] = self.index[t].get(d_id, 0) + 1

        self.avg_dl = total_tokens / len(documents) if documents else 0

    def save(self):
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        with open(self.index_path, "wb") as f:
            pickle.dump({
                "index": self.index,
                "doc_lengths": self.doc_lengths,
                "avg_dl": self.avg_dl,
                "doc_map": self.doc_map
            }, f)

    def load(self):
        if not os.path.exists(self.index_path): return False
        try:
            with open(self.index_path, "rb") as f:
                data = pickle.load(f)
                self.index, self.doc_lengths, self.avg_dl, self.doc_map = data["index"], data["doc_lengths"], data["avg_dl"], data["doc_map"]
            return True
        except:
            return False

    def bm25_search(self, query, limit=5):
        tokens = self._tokenize(query)
        scores, k1, b, N = {}, 1.5, 0.75, len(self.doc_lengths)
        if N == 0: return []

        for t in tokens:
            if t not in self.index: continue
            df = len(self.index[t])
            # BM25 IDF formula
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
            for d_id, tf in self.index[t].items():
                dl = self.doc_lengths[d_id]
                denom = tf + k1 * (1 - b + b * (dl / self.avg_dl))
                scores[d_id] = scores.get(d_id, 0) + idf * (tf * (k1 + 1)) / denom

        res = []
        for d_id, score in scores.items():
            doc = self.doc_map[d_id]
            res.append({
                "id": d_id,
                "score": score,
                "title": doc.get("title", "Untitled"),
                "document": doc.get("description") or doc.get("text") or doc.get("document") or ""
            })
        return sorted(res, key=lambda x: x["score"], reverse=True)[:limit]
