import subprocess

def build_prompt(question, chunks):
    answer = "Если в источниках есть ответ, дай его и скопируй ID дословно в квадратных скобках. Если ответа нет, напиши “Данных недостаточно” без ссылки\n"
    for chunk in chunks:
        answer += f"[{chunk['id']}] {chunk['text']}\n"
    answer += f"{question}"
    return answer

def generate_answer(prompt):
    result = subprocess.run(["ollama", "run", "mistral", prompt], check=True, capture_output=True, text=True)
    return result.stdout.strip()
