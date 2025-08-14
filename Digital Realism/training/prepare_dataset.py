import json
import os

# Путь к исходному тексту
SOURCE_FILE = "data/raw/digital_realism.txt"
OUTPUT_FILE = "data/dataset.jsonl"

# Готовые примеры диалогов
seed_dialogs = [
    {"user": "Можете вставить", "assistant": "Неограниченное кол-во диалогов"},


]

dataset = []

# Умножаем частоту seed-примеров
repeat_factor = 15
for _ in range(repeat_factor):
    for d in seed_dialogs:
        dataset.append({"text": f"user: {d['user']}\nassistant: {d['assistant']}"})

# Добавляем основной текст в формате user/assistant
if os.path.exists(SOURCE_FILE):
    with open(SOURCE_FILE, "r", encoding="utf-8") as f:
        text = f.read().strip()

    chunk_size = 250  # символов в куске
    chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    for chunk in chunks:
        dataset.append({"text": f"user: Расскажи подробнее\nassistant: {chunk}"})
else:
    print(f"[ERROR] Файл {SOURCE_FILE} не найден.")

# Сохраняем датасет
os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for item in dataset:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"✅ Датасет сохранён в {OUTPUT_FILE}. Всего примеров: {len(dataset)}")
