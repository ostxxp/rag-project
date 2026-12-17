from time import perf_counter
import json
from sentence_transformers import SentenceTransformer
from transformers import logging as hf_logging
import numpy as np
from pathlib import Path
from time import time

def load_chunks(path):
    answer = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            new_row = json.loads(line)
            answer.append(new_row)
    return answer

def cos_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def score_chunks(query_embedding, chunk_embeddings):
    return np.dot(query_embedding, chunk_embeddings.T) / (np.linalg.norm(query_embedding) * np.linalg.norm(chunk_embeddings, axis=1))

def top_k_chunks(chunks, scores, k=3):
    answer = []
    for index in reversed(np.argsort(scores)[-k:]):
        answer.append((chunks[index], scores[index]))
    return answer

def retrieve(question, model, chunks, chunk_embeddings, k=3):
    question_encoded = model.encode(question)
    scores = score_chunks(question_encoded, chunk_embeddings)
    return top_k_chunks(chunks, scores, k)



if __name__ == "__main__":
    chunks = load_chunks("data/chunks/chunks.jsonl")
    hf_logging.disable_progress_bar()
    model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        local_files_only=True,
    )
    cache_path = Path("data/chunks/embeddings.npy")
    if cache_path.exists():
        chunk_embeddings = np.load(cache_path)
    else:
        print("Первый запуск: считаю эмбеддинги чанков…", flush=True)
        texts = [chunk["text"] for chunk in chunks]
        chunk_embeddings = model.encode(texts, show_progress_bar=True)
        np.save(cache_path, chunk_embeddings)
    
    while True:
        question = input("Введите вопрос: ")

        try:
            k = int(input("Введите количество лучших документов (по умолчанию 3 - enter) "))
            top_chunks = retrieve(question, model, chunks, chunk_embeddings, k)
        except:
            top_chunks = retrieve(question, model, chunks, chunk_embeddings)

        s = "документов" if len(top_chunks) % 10 != 1 else "документа"
        print(f"Максимальная схожесть у {s}:\n")
        for top_chunk in top_chunks:
            print(f"{top_chunk[1]:.2f}: {top_chunk[0]['text']}\n")
    