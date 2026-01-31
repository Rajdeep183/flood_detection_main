"""Vector Database for Flood Images"""
import numpy as np
try:
    import faiss
    import pickle
except ImportError:
    print("Install faiss-cpu and pickle")

class FloodVectorDatabase:
    def __init__(self, db_path="flood_vector_db"):
        self.db_path = db_path
        self.index = None
        self.metadata = []

    def add_to_database(self, embedding, metadata):
        """Add image embedding to database"""
        if self.index is None:
            dimension = len(embedding)
            self.index = faiss.IndexFlatIP(dimension)

        self.index.add(embedding.reshape(1, -1).astype(np.float32))
        self.metadata.append(metadata)

    def search_similar(self, query_embedding, k=5):
        """Search for similar images"""
        if self.index is None:
            return []

        distances, indices = self.index.search(
            query_embedding.reshape(1, -1).astype(np.float32), k
        )

        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.metadata):
                results.append({
                    'metadata': self.metadata[idx],
                    'similarity': float(distances[0][i])
                })
        return results

    def save_database(self):
        """Save to disk"""
        import os
        os.makedirs(self.db_path, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, f"{self.db_path}/index.faiss")
        with open(f"{self.db_path}/metadata.pkl", "wb") as f:
            pickle.dump(self.metadata, f)

    def load_database(self):
        """Load from disk"""
        if os.path.exists(f"{self.db_path}/index.faiss"):
            self.index = faiss.read_index(f"{self.db_path}/index.faiss")
        if os.path.exists(f"{self.db_path}/metadata.pkl"):
            with open(f"{self.db_path}/metadata.pkl", "rb") as f:
                self.metadata = pickle.load(f)