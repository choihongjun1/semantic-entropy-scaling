import json
import itertools
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np

NLI_MODEL = "microsoft/deberta-large-mnli"
tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL)
model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL)
model.eval()

LABEL2ID = {v: k for k, v in model.config.id2label.items()}
ENTAILMENT_ID = LABEL2ID["ENTAILMENT"]

def are_equivalent(a, b):
    """양방향으로 하나라도 entailment면 의미적으로 동치로 간주 (Kuhn et al. 방식)"""
    if a.strip().lower() == b.strip().lower():
        return True
    with torch.no_grad():
        inputs_ab = tokenizer(a, b, return_tensors="pt", truncation=True)
        pred_ab = torch.softmax(model(**inputs_ab).logits, dim=-1).argmax().item()
        inputs_ba = tokenizer(b, a, return_tensors="pt", truncation=True)
        pred_ba = torch.softmax(model(**inputs_ba).logits, dim=-1).argmax().item()
    return pred_ab == ENTAILMENT_ID and pred_ba == ENTAILMENT_ID

def cluster_samples(samples):
    """샘플들을 의미적 동치 클러스터로 그룹화"""
    clusters = []
    for s in samples:
        placed = False
        for cluster in clusters:
            if are_equivalent(s, cluster[0]):
                cluster.append(s)
                placed = True
                break
        if not placed:
            clusters.append([s])
    return clusters

def semantic_entropy(clusters, total):
    probs = [len(c) / total for c in clusters]
    return -sum(p * np.log(p) for p in probs if p > 0)

def is_correct(samples, gold_answers):
    """다수결 답변이 정답과 일치하는지"""
    from collections import Counter
    normalized = [s.strip().lower() for s in samples]
    most_common = Counter(normalized).most_common(1)[0][0]
    gold_lower = [g.strip().lower() for g in gold_answers]
    return any(g in most_common or most_common in g for g in gold_lower)

def process_file(input_file, output_file):
    results = []
    with open(input_file) as f:
        lines = f.readlines()

    for idx, line in enumerate(lines):
        record = json.loads(line)
        samples = record["samples"]
        clusters = cluster_samples(samples)
        entropy = semantic_entropy(clusters, len(samples))
        correct = is_correct(samples, record["gold_answers"])

        results.append({
            "question_id": record["question_id"],
            "question": record["question"],
            "num_clusters": len(clusters),
            "semantic_entropy": entropy,
            "correct": correct,
            "samples": samples,
        })

        if (idx + 1) % 20 == 0:
            print(f"{idx + 1}/{len(lines)} 처리 완료")

    with open(output_file, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print("저장 완료:", output_file)

if __name__ == "__main__":
    import sys
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    process_file(input_file, output_file)
