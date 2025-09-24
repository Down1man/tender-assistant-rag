import os
from pathlib import Path
from typing import List, Tuple
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class FaissVectorStore:
    def __init__(self, model_name: str, index_dir: str = "./indexes"):
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / "faiss.index"
        self.meta_path = self.index_dir / "meta.npy"

        if self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            self.metadatas = list(np.load(self.meta_path, allow_pickle=True))
        else:
            self.index = faiss.IndexFlatL2(self.dim)
            self.metadatas = []

    def embed(self, texts: List[str]) -> np.ndarray:
        return np.array(self.model.encode(texts, show_progress_bar=False), dtype="float32")

    def add(self, texts: List[str], metadatas: List[dict]):
        vectors = self.embed(texts)
        if vectors.shape[1] != self.dim:
            raise ValueError("Embedding dimension mismatch.")
        self.index.add(vectors)
        self.metadatas.extend(metadatas)
        self._save()

    def search(self, query: str, top_k: int = 5) -> List[Tuple[dict, float]]:
        q_vec = np.array(self.model.encode([query]), dtype="float32")
        D, I = self.index.search(q_vec, top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0 or idx >= len(self.metadatas):
                continue
            results.append((self.metadatas[idx], float(score)))
        return results

    def _save(self):
        faiss.write_index(self.index, str(self.index_path))
        np.save(self.meta_path, np.array(self.metadatas, dtype=object), allow_pickle=True)
