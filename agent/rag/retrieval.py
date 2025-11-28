
import os
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

class DocChunk:
    def __init__(self, chunk_id, content, source):
        self.chunk_id = chunk_id
        self.content = content
        self.source = source

class DocRetriever:
    def __init__(self, docs_dir="e:\PycharmProjects\AI_Assignment_DSPy\docs"):
        self.chunks = []
        self.chunk_texts = []
        self.chunk_ids = []
        self.sources = []
        self._load_and_chunk_docs(docs_dir)
        self.vectorizer = TfidfVectorizer().fit(self.chunk_texts)
        self.chunk_vectors = self.vectorizer.transform(self.chunk_texts)

    def _load_and_chunk_docs(self, docs_dir):
        chunk_size = 80  # chars per chunk (tunable)
        for fname in os.listdir(docs_dir):
            if fname.endswith('.md'):
                path = os.path.join(docs_dir, fname)
                with open(path, 'r', encoding='utf-8') as f:
                    text = f.read()
                # Split by headings or paragraphs
                splits = re.split(r'\n## |\n- ', text)
                for i, chunk in enumerate(splits):
                    chunk = chunk.strip()
                    if chunk:
                        chunk_id = f"{fname.replace('.md','')}::chunk{i}"
                        self.chunks.append(DocChunk(chunk_id, chunk, fname))
                        self.chunk_texts.append(chunk)
                        self.chunk_ids.append(chunk_id)
                        self.sources.append(fname)

    def retrieve(self, query, top_k=3):
        query_vec = self.vectorizer.transform([query])
        scores = np.asarray((self.chunk_vectors * query_vec.T).todense()).flatten()
        top_indices = scores.argsort()[::-1][:top_k]
        results = []
        for idx in top_indices:
            results.append({
                "chunk_id": self.chunk_ids[idx],
                "content": self.chunk_texts[idx],
                "source": self.sources[idx],
                "score": float(scores[idx])
            })
        return results
