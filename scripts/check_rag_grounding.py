"""A local smoke test for retrieval and evidence-based answers."""
import re

from sentence_transformers import SentenceTransformer

from src.generation import build_prompt, generate_answer
from src.main import EMBEDDING_MODEL
from src.retrieval import retrieve


QUESTION = "Какой цвет появляется на индикаторе стенда «Скат-714» при успешной проверке?"
EXPECTED = "лилов"
SOURCE = {
    "id": "skat-indicator",
    "text": "После успешной проверки индикатор стенда «Скат-714» светится лиловым цветом.",
}
OTHER_CHUNKS = [
    {"id": "skat-schedule", "text": "Стенд «Скат-714» проверяют каждый понедельник."},
    {"id": "skat-logs", "text": "Журналы стенда «Скат-714» хранятся 12 дней."},
]


def check_case(model, title, corpus, expected_source):
    print(f"\n{title}", flush=True)
    embeddings = model.encode([chunk["text"] for chunk in corpus])
    ranked = retrieve(QUESTION, model, corpus, embeddings, k=1)
    context = [chunk for chunk, _ in ranked]
    ids = [chunk["id"] for chunk in context]
    print("Поиск вернул:", ", ".join(ids), flush=True)
    if expected_source and expected_source not in ids:
        print("ПРОВАЛ ПОИСКА: фрагмент с ответом не попал в контекст.")
        return False

    print("Ждём локальный ответ Mistral…", flush=True)
    answer = generate_answer(build_prompt(QUESTION, context))
    print(answer)
    answer_text = answer.casefold()
    citations = set(re.findall(r"\[([^\[\]\n]+)\]", answer))
    if expected_source:
        passed = EXPECTED in answer_text and citations == {expected_source}
    else:
        passed = "данных недостаточно" in answer_text and not citations and EXPECTED not in answer_text

    print("ОК" if passed else "ПРОВАЛ ГЕНЕРАЦИИ")
    return passed


def main():
    model = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
    no_evidence = check_case(model, "1. Без ответа в корпусе", OTHER_CHUNKS, None)
    with_evidence = check_case(
        model, "2. С ответом в корпусе", [*OTHER_CHUNKS, SOURCE], SOURCE["id"]
    )
    return 0 if no_evidence and with_evidence else 1


if __name__ == "__main__":
    raise SystemExit(main())
