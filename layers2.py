import requests
from layers1 import ask, sentence_scores, OLLAMA_URL, MODEL


def generate(prompt, temperature=0.0, max_tokens=None):
    options = {"temperature": temperature}
    if max_tokens:
        options["num_predict"] = max_tokens
    r = requests.post(OLLAMA_URL, json={
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": options,
    })
    return r.json()["message"]["content"]


def supported(sentence, context):
    prompt = (f"Context: {context}\n\nSentence: {sentence}\n\n"
              "Is the sentence supported by the context above? Answer Yes or No only.")
    reply = generate(prompt, temperature=0.0, max_tokens=3)
    return reply.strip().lower().startswith("yes")


def consistency_risk(sentence, samples):
    votes = [supported(sentence, s) for s in samples]
    return 1 - sum(votes) / len(votes)


if __name__ == "__main__":
    questions = [
        "What is the capital of France?",
        "Who was the 12th President of the United States?",
        "Who won the Booker Prize in 1987?",
        "What is the atomic number of hafnium?",
    ]
    for q in questions:
        answer, lp = ask(q)
        samples = [generate(q, temperature=0.8) for _ in range(3)]
        print("\nQ:", q)
        print("A:", answer)
        for sentence, ent in sentence_scores(lp):
            risk = consistency_risk(sentence, samples)
            print(f"   entropy={ent:.3f} | inconsistency={risk:.2f} | {sentence}")