import html
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="TRUST RAG-Lite", page_icon="🔍", layout="centered")

COLORS = {"Low risk": "#2E8B57", "Unsure": "#D9822B", "High risk": "#B03A48"}


def level(risk):
    if risk < 0.15:
        return "Low risk"
    return "Unsure" if risk < 0.5 else "High risk"


def mark(text, risk):
    c = COLORS[level(risk)]
    return (f'<span style="background:{c}22; border-bottom:3px solid {c}; '
            f'padding:2px 3px">{html.escape(text)}</span>')


def show_score(l1, l2):
    risk = (l1 + l2) / 2
    name = level(risk)
    st.markdown(f"<h3 style='color:{COLORS[name]}'>{name}: {risk:.0%}</h3>",
                unsafe_allow_html=True)
    st.progress(min(risk, 1.0))
    a, b = st.columns(2)
    a.metric("Model doubt (Layer 1)", f"{l1:.0%}", help="Based on token entropy")
    b.metric("Disagreement (Layer 2)", f"{l2:.0%}",
             help="How often other sampled answers did not support this one")


@st.cache_data
def load_results():
    df = pd.read_csv("results.csv")
    df["risk"] = (df["layer1"] + df["layer2"]) / 2
    return df


def run_live(question, n):
    # imported here so demo mode works without Ollama
    from layers1 import ask, sentence_scores, token_entropy
    from layers2 import generate, consistency_risk
    with st.status("Checking the answer", expanded=True) as status:
        st.write("Generating the answer")
        answer, lp = ask(question)
        st.write(f"Asking {n} more times")
        samples = [generate(question, temperature=0.8) for _ in range(n)]
        st.write("Comparing answers")
        rows = [(s, min(e / 0.5, 1.0), consistency_risk(s, samples))
                for s, e in sentence_scores(lp)]
        status.update(label="Check complete", state="complete", expanded=False)
    tokens = [(t["token"], min(token_entropy(t) / 0.5, 1.0)) for t in lp]
    return {"question": question, "rows": rows, "samples": samples, "tokens": tokens}


st.title("🔍 TRUST RAG-Lite")
st.write("How much should you trust an AI answer? Check its confidence and consistency.")

with st.sidebar:
    mode = st.radio("Mode", ["Demo (saved results)", "Live (needs Ollama)"])
    n_samples = st.slider("Extra answers (live mode)", 2, 5, 3)
    st.caption("Future scope: Layer 3, evidence check using Wikipedia.")

check_tab, eval_tab, how_tab = st.tabs(["Check an answer", "Evaluation", "How it works"])

with check_tab:
    if mode.startswith("Demo"):
        df = load_results()
        st.info("These are saved results from earlier runs, not live answers.")
        q = st.selectbox("Pick a question", df["question"])
        row = df[df["question"] == q].iloc[0]
        st.markdown(mark(row["answer"], row["risk"]), unsafe_allow_html=True)
        show_score(row["layer1"], row["layer2"])
        if st.toggle("Reveal whether the answer was correct"):
            if row["correct"] == 1:
                st.success("The answer was correct.")
            else:
                st.error("The answer was wrong.")
    else:
        with st.form("ask"):
            question = st.text_input("Ask a question")
            go = st.form_submit_button("Check answer")
        if go and question.strip():
            try:
                st.session_state.result = run_live(question, n_samples)
            except (requests.RequestException, KeyError):
                st.session_state.pop("result", None)
                st.error("Could not get a reply from the model. Start Ollama and "
                         "pull llama3.2:3b, or switch to demo mode.")
        res = st.session_state.get("result")
        if res and res["rows"]:
            rows = res["rows"]
            st.caption(res["question"])
            st.markdown(" ".join(mark(s, (a + b) / 2) for s, a, b in rows),
                        unsafe_allow_html=True)
            show_score(sum(r[1] for r in rows) / len(rows),
                       sum(r[2] for r in rows) / len(rows))
            for i, (s, a, b) in enumerate(rows, 1):
                with st.expander(f"Sentence {i}: {level((a + b) / 2)}"):
                    st.write(s)
                    st.write(f"Model doubt {a:.0%}, disagreement {b:.0%}")
            with st.expander("Token confidence heatmap"):
                st.markdown("".join(mark(t, r) for t, r in res["tokens"]),
                            unsafe_allow_html=True)
            with st.expander("Other sampled answers"):
                for s in res["samples"]:
                    st.write("- " + s)

with eval_tab:
    df = load_results()
    wrong = int((df["correct"] == 0).sum())
    a, b, c = st.columns(3)
    a.metric("Questions", len(df))
    b.metric("Wrong answers", wrong)
    c.metric("Model accuracy", f"{df['correct'].mean():.0%}")
    limit = st.slider("Flag answers with risk at or above", 0.0, 1.0, 0.5, 0.05)
    flagged = df["risk"] >= limit
    a, b = st.columns(2)
    a.metric("Wrong answers caught", f"{int((flagged & (df['correct'] == 0)).sum())} of {wrong}")
    b.metric("False alarms", int((flagged & (df["correct"] == 1)).sum()))
    st.dataframe(df[["question", "correct", "layer1", "layer2", "risk"]]
                 .sort_values("risk", ascending=False), hide_index=True)
    st.caption("This is a small test set, so treat these numbers as early results.")

with how_tab:
    st.markdown("""
1. The model answers your question.
2. **Layer 1** checks how unsure it was while writing each token.
3. **Layer 2** asks the same question again and checks whether the answers agree.
4. The two scores are averaged into a risk score.

A low score is not proof that an answer is true.
""")
