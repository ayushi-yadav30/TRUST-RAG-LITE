# TRUST RAG-Lite

A hallucination risk detector for a local LLM. It estimates how much an AI answer can be trusted, using the model’s confidence and consistency.

## How it works

1. **Generate:** `llama3.2:3b` answers the question through Ollama.
2. **Layer 1, confidence:** token-level entropy shows how unsure the model was.
3. **Layer 2, consistency:** inspired by SelfCheckGPT, the model answers again and each sentence is checked against those samples.
4. **Risk score:** the average of both layers.

| Risk | Label |
|---|---|
| Below 15% | Low risk |
| 15% to below 50% | Unsure |
| 50% and above | High risk |

## Features

- Demo mode with saved results (no Ollama needed)
- Live mode with sentence-wise risk and a token confidence heatmap
- Evaluation tab with an adjustable risk threshold

## Tech stack

Python, Streamlit, Ollama, pandas, requests

## Run locally

Install [Ollama](https://ollama.com) (a recent version, with logprobs support), then:

```bash
ollama pull llama3.2:3b
pip install -r requirements.txt
python -m streamlit run app.py
```

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `layers1.py` | Answer generation and token entropy |
| `layers2.py` | Consistency check |
| `results.csv` | Saved evaluation results |

## Early results

On 25 factual questions (3 answered wrongly by the model), with 3 samples per question:

| Method | AUROC |
|---|---|
| Layer 1 only | 1.00 |
| Layer 2 only | 0.95 |
| Layer 1 + 2 | 1.00 |

The test set is very small, so these numbers are preliminary. They do not yet show that combining the layers is better than Layer 1 alone.

## Limitations

- A model can be confidently and consistently wrong.
- A high score means “verify this”, not “this is false”.
- The system is slow on low-end laptops, as it calls the model many times.

## Future scope

- Layer 3: evidence retrieval from Wikipedia (the retrieval part of RAG)
- Larger and harder evaluation dataset

## Author

Ayushi Pradeep Yadav
