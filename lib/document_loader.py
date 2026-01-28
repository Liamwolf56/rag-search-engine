import json

def load_documents(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
        # Handle both flat lists and {"movies": [...]} structures
        if isinstance(data, dict) and "movies" in data:
            return data["movies"]
        return data
