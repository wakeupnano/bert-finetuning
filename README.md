# Fine-Tuning BERT for Multi-Task NLP

Fine-tuning `bert-base-cased` on three NLP tasks — sentiment analysis, natural language inference, and named entity recognition — using the HuggingFace ecosystem.

## Results

| Task | Dataset | Metric | Score |
|------|---------|--------|-------|
| Sentiment Analysis | Yelp Reviews (5-class) | Accuracy | 55.7% |
| Natural Language Inference | MultiNLI | Accuracy | 55.2% |
| Named Entity Recognition | CoNLL-2003 | Overall F1 | 88.5% |

Zero-shot BERT baseline on sentiment analysis: **24%** (barely above random chance for 5-class classification), which motivates the fine-tuning approach.

**NER breakdown:**

| Entity | Precision | Recall | F1 |
|--------|-----------|--------|----|
| PER | 95.4% | 96.8% | 96.1% |
| LOC | 92.4% | 91.3% | 91.9% |
| ORG | 82.6% | 84.9% | 83.7% |
| MISC | 67.0% | 85.1% | 75.0% |

## Tasks

### Section 1 — Zero-Shot Sentiment Analysis
Applies BERT's masked language modeling head directly to Yelp reviews without any fine-tuning, using a fill-in-the-blank template (`"I give it a score of [MASK] out of 5"`). Establishes a baseline before training.

### Section 2 — Sentiment Analysis (Yelp Reviews)
Fine-tunes BERT with a sequence classification head on the [Yelp Reviews Full](https://huggingface.co/datasets/yelp_review_full) dataset to predict 1–5 star ratings.

### Section 3 — Natural Language Inference (MultiNLI)
Fine-tunes BERT on the [MultiNLI](https://huggingface.co/datasets/multi_nli) dataset to classify premise-hypothesis pairs as entailment, neutral, or contradiction. Uses the `[SEP]` token to encode both sequences jointly.

### Section 4 — Named Entity Recognition (CoNLL-2003)
Fine-tunes BERT with a token classification head on [CoNLL-2003](https://huggingface.co/datasets/eriktks/conll2003) to tag named entities (PER, ORG, LOC, MISC) using BIO tagging. Handles BERT's subword tokenization by redistributing NER tags across sub-tokens.

## Setup

```bash
pip install -r requirements.txt
```

Then open `Fine_Tuning_Transformers_for_Multi_Task_NLP.ipynb` in Jupyter or Google Colab. A GPU runtime is strongly recommended — training takes ~5 minutes per section on GPU vs. significantly longer on CPU.

## Requirements

```
torch
transformers
datasets
evaluate
accelerate
seqeval
dill
scikit-learn
```

> **Note:** This notebook targets `transformers` v5+ and `datasets` v3+. Several compatibility fixes were applied to work with current library versions:
> - Replaced `evaluate.evaluator()` (which depended on the removed `TFPreTrainedModel`) with manual evaluation loops using `evaluate.load()`
> - Switched CoNLL-2003 to `eriktks/conll2003` (parquet-native) since dataset scripts are no longer supported in recent `datasets` versions
> - Added `truncation=True` to pipeline calls to handle sequences exceeding BERT's 512-token limit

## Training Configuration

All three models use the same hyperparameters:

| Parameter | Value |
|-----------|-------|
| Base model | `bert-base-cased` |
| Learning rate | 5e-5 |
| Epochs | 3 |
| Batch size | 8 |
| Training examples | 1,000 (subsampled) |
| Eval examples | 1,000 (subsampled) |
