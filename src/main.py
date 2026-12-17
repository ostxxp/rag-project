from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from src.generation import build_prompt, generate_answer
from src.retrieval import load_chunks, retrieve


CHUNK_DIR = Path(__file__).resolve().parents[1] / "data" / "chunks"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def main():
    print("Загружаю поиск и готовые эмбеддинги…", flush=True)
    chunks = load_chunks(CHUNK_DIR / "chunks.jsonl")
    chunk_embeddings = np.load(CHUNK_DIR / "embeddings.npy")
    if len(chunks) != len(chunk_embeddings):
        raise ValueError("Число чанков не совпадает с размером кэша эмбеддингов.")

    model = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
    question = "Что делает GROUP BY в SQL?"
    print(f"Готово: {len(chunks)} чанков. Вопрос: {question}")

    # Здесь свяжи retrieve, build_prompt и generate_answer.
    ranked_chunks = retrieve(question, model, chunks, chunk_embeddings)
    context_chunks = [chunk for chunk, _ in ranked_chunks]
    prompt = build_prompt(question, context_chunks)
    print(prompt)
    print(generate_answer(prompt))

if __name__ == "__main__":
    main()
