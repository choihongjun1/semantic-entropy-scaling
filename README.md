# Semantic Entropy Hallucination Detection: Does Model Scale Help?

An investigation into whether semantic entropy -- a black-box uncertainty
signal for detecting hallucinations, based on
[Kuhn et al., "Detecting Hallucinations Using Semantic Entropy" (Nature, 2024)](https://www.nature.com/articles/s41586-024-07421-0)
-- becomes more or less effective as model scale increases, comparing
Qwen2.5-7B-Instruct against Qwen2.5-72B-Instruct on TriviaQA.

## Background

Semantic entropy estimates a model's uncertainty about a question by
sampling multiple answers at high temperature, clustering them by
semantic equivalence (via NLI-based bidirectional entailment), and
computing the entropy of the resulting cluster distribution. Low
entropy means the model consistently gives the same (semantically
equivalent) answer; high entropy means its answers disagree with each
other. The hypothesis is that high entropy correlates with
hallucination / factual error.

This experiment asks a follow-up question: as models get larger and
more accurate, do they also become better calibrated (i.e. does
semantic entropy remain a good signal for their errors), or does
scale make models more confidently wrong?

## Environment

- GPU: NVIDIA RTX 6000 Ada Generation, GreenIDC M2 server
  - Qwen2.5-7B-Instruct: TP=1
  - Qwen2.5-72B-Instruct: TP=4
- Serving: vLLM 0.26.0 (OpenAI-compatible API)
- Dataset: TriviaQA (`mandarjoshi/trivia_qa`, `rc.nocontext` config,
  validation split), random 200-question sample (seed=42)
- NLI model for clustering: `microsoft/deberta-large-mnli`
- Sampling: N=10 answers per question, temperature=1.0, max_tokens=32

## Method

For each question:

1. Generate 10 answers from the model at temperature=1.0
2. Cluster answers into semantic equivalence classes: two answers are
   merged into the same cluster if bidirectional NLI entailment holds
   between them (or they are string-identical)
3. Compute semantic entropy over the resulting cluster size
   distribution: H = -sum(p_i * log(p_i))
4. Determine correctness via majority-vote answer matched against
   TriviaQA gold aliases
5. Evaluate semantic entropy as a hallucination detector using AUROC
   (can entropy alone distinguish correct from incorrect answers?)

## Results

### Qwen2.5-7B-Instruct

    Accuracy: 52.5%
    Mean entropy (correct answers):   0.214
    Mean entropy (incorrect answers): 0.939
    AUROC: 0.779

### Qwen2.5-72B-Instruct

    Accuracy: 74.0%
    Mean entropy (correct answers):   0.089
    Mean entropy (incorrect answers): 0.566
    AUROC: 0.746

### Comparison

| Metric | 7B | 72B | Change |
|---|---|---|---|
| Accuracy | 52.5% | 74.0% | +21.5 pp |
| Mean entropy, correct | 0.214 | 0.089 | -58% |
| Mean entropy, incorrect | 0.939 | 0.566 | -40% |
| AUROC | 0.779 | 0.746 | -0.033 |

## Findings

### 1. Scaling improves both accuracy and overall confidence

Qwen2.5-72B answered 21.5 percentage points more questions correctly
than the 7B model, and was substantially more self-consistent overall
(lower entropy across the board). This matches the expected effect of
scale on raw capability.

### 2. Scaling narrowed the entropy gap between correct and incorrect answers

The key finding is that AUROC slightly decreased with scale, despite
the large accuracy gain. The reason is visible in the entropy values
themselves: the 72B model's entropy on *incorrect* answers dropped
from 0.939 to 0.566 -- a much larger relative drop than on correct
answers. In other words, the larger model didn't just get better at
answering correctly; it also became more consistent (confident) when
it was wrong.

### 3. Qualitative example: "who is the patron saint of dancers?"

- Gold answer: St. Vitus
- Qwen2.5-7B: 7/10 samples said "St. Vitus" (correct, majority), 3/10
  said "St. Rita"
- Qwen2.5-72B: 10/10 samples were wrong, split between "Saint Cecilia"
  and "Saint Genesius" -- fully consistent, fully incorrect

This is a concrete instance of the pattern the aggregate statistics
show: the larger model can be more uniformly confident about a wrong
answer, which is exactly the scenario semantic entropy is least able
to catch.

## Conclusion

Scaling from 7B to 72B substantially improved raw accuracy, but did
not improve -- and slightly worsened -- the effectiveness of semantic
entropy as a hallucination detector on this dataset. This is
consistent with a broader concern in hallucination research: larger
models can become more confidently wrong, which undermines
uncertainty-based detection methods that rely on the model
"knowing what it doesn't know." A single-dataset, single-model-family
comparison should not be over-generalized, but the direction of the
effect (accuracy up, calibration-for-errors flat or down) is worth
further investigation across model families and datasets.

## Reproduction

    # Terminal 1: serve a model
    vllm serve Qwen/Qwen2.5-7B-Instruct --port 8002
    # or, for the 72B model:
    # vllm serve Qwen/Qwen2.5-72B-Instruct --port 8002 --tensor-parallel-size 4

    # Generate samples
    python3 generate_samples.py   # edit MODEL_NAME / OUTPUT_FILE at the top

    # Compute semantic entropy
    python3 compute_entropy.py generations_<model>.jsonl entropy_<model>.jsonl

## Files

    hallucination-experiment/
    ├── README.md
    ├── generate_samples.py        # sampling script (7B)
    ├── generate_samples_72b.py    # sampling script (72B)
    ├── compute_entropy.py         # NLI clustering + entropy + AUROC
    ├── trivia_qa_sample_200/      # cached 200-question sample
    ├── generations_qwen7b.jsonl
    ├── generations_qwen72b.jsonl
    ├── entropy_qwen7b.jsonl
    └── entropy_qwen72b.jsonl
