import math
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "llama3.2:3b"


def ask(question, temperature=0.0, top_k=10):
    r = requests.post(OLLAMA_URL, json={
        "model": MODEL,
        "messages": [{"role": "user", "content": question}],
        "stream": False,
        "logprobs": True,
        "top_logprobs": top_k,
        "options": {"temperature": temperature},
    })
    data = r.json()
    return data["message"]["content"], data["logprobs"]


def token_entropy(entry):
    # entropy over the top-k candidates (normalised so they sum to 1)
    probs = [math.exp(t["logprob"]) for t in entry["top_logprobs"]]
    total = sum(probs)
    probs = [p / total for p in probs]
    return -sum(p * math.log(p) for p in probs if p > 0)


def sentence_scores(logprobs):
    # returns a list of (sentence_text, average_entropy)
    sentences, text, ents = [], "", []
    for entry in logprobs:
        text += entry["token"]
        ents.append(token_entropy(entry))
        if entry["token"].strip() in (".", "!", "?"):
            sentences.append((text.strip(), sum(ents) / len(ents)))
            text, ents = "", []
    if text.strip():
        sentences.append((text.strip(), sum(ents) / len(ents)))
    return sentences


if __name__ == "__main__":
    questions = [
        "What is the capital of France?",
        "Who wrote the 1974 novel 'The Sunlit Garden of Marrow'?",
    ]
    for q in questions:
        answer, lp = ask(q)
        print("\nQ:", q)
        print("A:", answer)
        for sentence, ent in sentence_scores(lp):
            print(f"   entropy={ent:.3f} | {sentence}")