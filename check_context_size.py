"""
Quick check: how many tokens does each K value actually produce, and does it
blow past FLAN-T5's 512-token limit?

Uses the same first example your trial notebook already pulled from NQ
(the "Trade winds" question), so the numbers here line up with what you've
already seen. Only loads the tokenizer, not the full model, so this runs in
under a minute even on CPU.

Run in Colab:
    !pip install -q datasets beautifulsoup4 transformers
    python check_context_size.py
"""

from bs4 import BeautifulSoup
from datasets import load_dataset
from transformers import AutoTokenizer

CHUNK_SIZE = 25  # matches the main pipeline's chunk size, not the old 100
K_VALUES = [0, 1, 3, 5, 10]
MODEL_NAME = "google/flan-t5-small"
MAX_TOKENS = 512


def get_example():
    ds = load_dataset(
        "google-research-datasets/natural_questions", split="validation", streaming=True
    )
    return next(iter(ds))


def chunk(text, size=CHUNK_SIZE):
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def build_prompt(question, context):
    if context:
        return (
            f"Answer the question using only the context provided.\n\n"
            f"Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
        )
    return f"Answer the question.\n\nQuestion:\n{question}\n\nAnswer:"


if __name__ == "__main__":
    example = get_example()
    question = example["question"]["text"]
    html = example["document"]["html"]
    text = BeautifulSoup(html, "html.parser").get_text(" ", strip=True)
    chunks = chunk(text)

    print(f"Question: {question}")
    print(f"Document: {example['document']['title']} ({len(chunks)} chunks of ~{CHUNK_SIZE} words)\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print(f"{'K':>4} | {'words':>7} | {'tokens':>7} | over 512?")
    for k in K_VALUES:
        top_chunks = chunks[:k]  # order doesn't matter for a token count, just need k of them
        context = "\n\n".join(top_chunks)
        prompt = build_prompt(question, context)
        n_tokens = len(tokenizer(prompt)["input_ids"])
        n_words = len(prompt.split())
        flag = "yes -- will be truncated" if n_tokens > MAX_TOKENS else "no"
        print(f"{k:>4} | {n_words:>7} | {n_tokens:>7} | {flag}")
