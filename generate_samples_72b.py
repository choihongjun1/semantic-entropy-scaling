import json
from datasets import load_from_disk
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8002/v1", api_key="dummy")
MODEL_NAME = "Qwen/Qwen2.5-72B-Instruct"
N_SAMPLES = 10
OUTPUT_FILE = "generations_qwen72b.jsonl"

ds = load_from_disk("trivia_qa_sample_200")

with open(OUTPUT_FILE, "w") as f:
    for i, item in enumerate(ds):
        question = item["question"]
        gold_answers = item["answer"]["normalized_aliases"] + [item["answer"]["normalized_value"]]

        samples = []
        for _ in range(N_SAMPLES):
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": "Answer the question concisely in a few words. Do not explain."},
                    {"role": "user", "content": question},
                ],
                temperature=1.0,
                max_tokens=32,
            )
            samples.append(resp.choices[0].message.content.strip())

        record = {
            "question_id": item["question_id"],
            "question": question,
            "gold_answers": gold_answers,
            "samples": samples,
        }
        f.write(json.dumps(record) + "\n")

        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(ds)} 완료")

print("생성 완료:", OUTPUT_FILE)
