from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")


def create_chunks(text, chunk_size=500):
    chunks = []

    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i + chunk_size])

    return chunks


def retrieve_relevant_chunks(chunks, question, top_k=3):

    chunk_embeddings = model.encode(chunks)

    question_embedding = model.encode([question])[0]

    similarities = np.dot(chunk_embeddings, question_embedding)

    top_indices = similarities.argsort()[-top_k:][::-1]

    relevant_chunks = [chunks[i] for i in top_indices]

    return relevant_chunks