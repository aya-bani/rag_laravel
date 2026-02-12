# rag_pipeline.py

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Load embedding model once
embed_model = SentenceTransformer("all-MiniLM-L6-v2")


# 1️⃣ Load documents
def load_documents(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# 2️⃣ Chunk text (character-based for simplicity)
def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


# 3️⃣ Create vector store (FAISS index)
def create_vector_store(chunks):
    embeddings = embed_model.encode(chunks)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    return index


# 4️⃣ Retrieve top-k relevant chunks
def retrieve(query, index, chunks, k=3):
    query_embedding = embed_model.encode([query])
    distances, indices = index.search(np.array(query_embedding), k)

    retrieved_chunks = [chunks[i] for i in indices[0]]

    return retrieved_chunks
