import json

with open("ragas_answers_cache.json", encoding="utf-8") as f:
    records = json.load(f)

lines = []

for i, record in enumerate(records, start=1):
    lines.append(f"{i}. {record['question']}\n{record['answer']}")

with open("review_answers.txt", "w", encoding="utf-8") as f:
    f.write("\n\n".join(lines))

print(f"Created review_answers.txt with {len(records)} questions.")