"""
Runs the full retrieval + generation experiment across K = 0, 1, 3, 5, 10
and saves per-question results to a CSV.

Notes on the design:
- For each question we only search within the single Wikipedia document NQ
  provides for it (chunked into 100-word passages). There's no shared corpus
  across questions -- retrieval happens inside one document at a time.
- FLAN-T5-small was trained with a 512-token input budget. At 100 words per
  chunk, K=5 and K=10 go past that. IMPORTANT: the prompt is built as
  [instructions] + [Context] + [Question] + [Answer:], so if the whole thing
  got truncated by the tokenizer directly, truncation cuts from the END --
  which would delete the Question and the "Answer:" cue entirely, not just
  trim some context. That's a silent, serious bug, not just lost context.
  So instead we fit the CONTEXT to a token budget ourselves, reserving room
  for the instructions/question/answer cue up front, and only include as
  many of the top-ranked retrieved chunks as actually fit. The question is
  never the part that gets cut.
- `retrieval_hit` checks whether the reference answer actually shows up in
  whatever got retrieved -- same idea as the answer-containment check used
  in the DPR paper (Karpukhin et al., 2020).
- `retrieval_hit_in_used_context` checks the same thing but only against the
  chunks that actually made it into the prompt after budget-fitting -- this
  separates "the retriever found it" from "the budget cut it before the
  model ever saw it."

Start with N_QUESTIONS = 50 to get a real trial-run number, then bump it up
once that looks right. The full 500-question x 5-K run will take a while on
CPU, so don't jump straight there.

Output files (CSV, sample IDs, run log) are saved next to this script, not
wherever you happened to run python from.
"""

import csv
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime

import numpy as np
import torch
from bs4 import BeautifulSoup
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import faiss
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

N_QUESTIONS = 500
K_VALUES = [0, 1, 3, 5, 10]
# 25 words, not 100. At 100 (or even 50), the 512-token budget caps real
# content at only ~3-6 chunks no matter what K asks for, so K stops being a
# meaningfully different input above K=3 -- the independent variable breaks.
# At 25 words, even K=10 (10 chunks) fits inside the token budget with room
# to spare, so every K value in K_VALUES actually gets a different amount of
# context, all the way up to K=10. Tradeoff: smaller chunks carry less
# semantic context for the retriever, which likely costs some retrieval
# quality on its own (seen in the 50-word ablation already) -- worth naming
# as a limitation, not hidden.
CHUNK_SIZE_WORDS = 25
MAX_STREAM_SCAN = 8000

# The sample of WHICH questions to use never depends on chunk size, so it
# always lives at the same shared path -- this is what lets a 50-word run
# and a 100-word run be compared fairly, on the exact same 50 questions.
SAMPLE_IDS_PATH = os.path.join(SCRIPT_DIR, "frozen_sample_ids.json")

# Results/log files DO depend on chunk size, so each chunk size gets its own
# file instead of overwriting the other. At the original default (100) the
# filenames stay exactly as before, so nothing already referencing
# "nq_results.csv" breaks.
_suffix = "" if CHUNK_SIZE_WORDS == 100 else f"_chunk{CHUNK_SIZE_WORDS}"
RESULTS_CSV_PATH = os.path.join(SCRIPT_DIR, f"nq_results{_suffix}.csv")
LOG_PATH = os.path.join(SCRIPT_DIR, f"run_log{_suffix}.txt")
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
GEN_MODEL_NAME = "google/flan-t5-small"
MAX_INPUT_TOKENS = 512


class Tee:
    """Sends every print() to both the console and a log file, so the whole
    run's output can just be handed to a groupmate as one text file."""
    def __init__(self, path):
        self.terminal = sys.stdout
        self.log = open(path, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def normalize(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return text.split()


def f1_score(prediction, reference):
    pred_tokens = normalize(prediction)
    ref_tokens = normalize(reference)
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction, reference):
    return int(normalize(prediction) == normalize(reference))


def retrieval_hit(retrieved_chunks, reference):
    """Case-insensitive substring check: did the retrieved text actually
    contain the reference answer? Approximate, but good enough to separate
    retrieval failures from generation failures."""
    ref_norm = reference.lower().strip()
    if not ref_norm:
        return 0
    joined = " ".join(retrieved_chunks).lower()
    return int(ref_norm in joined)


def extract_example(raw):
    question = raw["question"]["text"]

    reference = None
    for ann in raw["annotations"]["short_answers"]:
        if ann["text"]:
            reference = ann["text"][0]
            break
    if reference is None:
        return None

    html = raw["document"]["html"]
    soup = BeautifulSoup(html, "html.parser")
    # Wikipedia footnote markers (e.g. "[99]", "[37]") show up as literal text
    # nodes in <sup class="reference"> tags. Left in, they pollute the chunked
    # context and the model sometimes just echoes one back as its "answer" --
    # drop those tags before extracting text.
    for sup in soup.find_all("sup", class_="reference"):
        sup.decompose()
    document_text = soup.get_text(" ", strip=True)
    # Catch any citation-style brackets that slipped through anyway (different
    # markup, edit artifacts, etc.)
    document_text = re.sub(r"\[\d+\]", "", document_text)
    document_text = re.sub(r"\s+", " ", document_text).strip()
    if len(document_text.split()) < 20:
        return None

    return {
        "id": raw["id"],
        "question": question,
        "document_text": document_text,
        "reference": reference,
    }


def build_frozen_sample():
    print("streaming NQ validation...")
    dataset = load_dataset(
        "google-research-datasets/natural_questions", split="validation", streaming=True
    )
    frozen = []
    scanned = 0
    for raw in dataset:
        scanned += 1
        ex = extract_example(raw)
        if ex is not None:
            frozen.append(ex)
        if len(frozen) >= N_QUESTIONS or scanned >= MAX_STREAM_SCAN:
            break
    print(f"scanned {scanned}, kept {len(frozen)} with usable short answers")

    with open(SAMPLE_IDS_PATH, "w", encoding="utf-8") as f:
        json.dump([ex["id"] for ex in frozen], f)
    print(f"saved ids to {SAMPLE_IDS_PATH} -- reuse this so every K run uses the same questions")
    return frozen


def load_or_build_frozen_sample():
    """If a frozen sample already exists (from an earlier chunk-size run),
    pull the exact same questions again instead of scanning for a fresh set.
    This is what makes a 50-word run and a 100-word run a fair, apples-to-
    apples comparison rather than two different samples that happen to be
    the same size."""
    if not os.path.exists(SAMPLE_IDS_PATH):
        return build_frozen_sample()

    with open(SAMPLE_IDS_PATH, "r", encoding="utf-8") as f:
        saved_ids = json.load(f)

    if len(saved_ids) < N_QUESTIONS:
        # The saved sample is smaller than what's being asked for now (e.g. it
        # was saved from a 50-question run and N_QUESTIONS is now 500) -- reusing
        # it would silently give back the old, smaller sample instead of a real
        # 500-question run. Build a fresh, bigger one instead. Since the stream
        # order is deterministic, the first N questions of this new sample will
        # still be the same N questions as before, so earlier comparisons stay valid.
        print(f"saved sample only has {len(saved_ids)} questions, need {N_QUESTIONS} -- building a bigger sample")
        return build_frozen_sample()

    wanted_ids = set(saved_ids)
    print(f"reusing the {len(wanted_ids)} questions already saved in {SAMPLE_IDS_PATH}")

    dataset = load_dataset(
        "google-research-datasets/natural_questions", split="validation", streaming=True
    )
    frozen = []
    scanned = 0
    for raw in dataset:
        scanned += 1
        if raw["id"] in wanted_ids:
            ex = extract_example(raw)
            if ex is not None:
                frozen.append(ex)
        if len(frozen) >= len(wanted_ids) or scanned >= MAX_STREAM_SCAN:
            break

    print(f"recovered {len(frozen)}/{len(wanted_ids)} questions from the saved sample")
    return frozen


def chunk_text(text, chunk_size=CHUNK_SIZE_WORDS):
    words = text.split()
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]


def retrieve_top_k(question, chunks, embed_model, k):
    if k == 0:
        return []

    chunk_embeddings = embed_model.encode(chunks, convert_to_numpy=True)
    faiss.normalize_L2(chunk_embeddings)
    index = faiss.IndexFlatIP(chunk_embeddings.shape[1])
    index.add(chunk_embeddings)

    question_embedding = embed_model.encode([question], convert_to_numpy=True)
    faiss.normalize_L2(question_embedding)

    k_eff = min(k, len(chunks))
    _, indices = index.search(question_embedding, k_eff)
    return [chunks[i] for i in indices[0]]


PROMPT_HEADER = "Answer the question using only the context provided.\n\nContext:\n"
PROMPT_NO_CONTEXT = "Answer the question.\n\n"


def build_prompt(question, context):
    if context:
        return f"{PROMPT_HEADER}{context}\n\nQuestion:\n{question}\n\nAnswer:"
    return f"{PROMPT_NO_CONTEXT}Question:\n{question}\n\nAnswer:"


def fit_context_to_budget(question, ranked_chunks, tokenizer, max_tokens=MAX_INPUT_TOKENS):
    """Keep adding the next most-relevant chunk only while it still fits the
    token budget, after reserving room for the fixed parts of the prompt
    (instructions + question + answer cue). This guarantees the question is
    always intact in the final prompt, even if it means using fewer chunks
    than K actually asked for.

    Returns (kept_chunks, chunks_requested, chunks_used).
    """
    fixed_text = f"{PROMPT_HEADER}\n\nQuestion:\n{question}\n\nAnswer:"
    reserved = len(tokenizer(fixed_text, truncation=False)["input_ids"])
    budget = max_tokens - reserved

    kept = []
    used_tokens = 0
    for chunk in ranked_chunks:
        chunk_tokens = len(tokenizer(chunk, truncation=False)["input_ids"])
        if used_tokens + chunk_tokens > budget:
            break
        kept.append(chunk)
        used_tokens += chunk_tokens

    return kept


ROW_FIELDS = [
    "id", "k", "question", "generated", "reference", "em", "f1",
    "retrieval_hit", "retrieval_hit_in_used_context", "chunks_requested",
    "chunks_used", "input_tokens", "truncated", "latency_sec",
]


def run_experiment(frozen_sample):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"using device: {device}")

    print(f"loading {EMBED_MODEL_NAME}...")
    embed_model = SentenceTransformer(EMBED_MODEL_NAME, device=device)

    print(f"loading {GEN_MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL_NAME).to(device)

    # Write results as they're produced, not just once at the very end -- a
    # multi-hour run is one disconnect away from losing everything otherwise.
    # Opened once, in "w", here; flushed after every row.
    csv_file = open(RESULTS_CSV_PATH, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=ROW_FIELDS)
    writer.writeheader()

    rows = []
    for k in K_VALUES:
        print(f"\nK = {k}")
        for i, ex in enumerate(frozen_sample):
            chunks = chunk_text(ex["document_text"])

            t0 = time.time()
            top_chunks = retrieve_top_k(ex["question"], chunks, embed_model, k)
            used_chunks = fit_context_to_budget(ex["question"], top_chunks, tokenizer)
            context = "\n\n".join(used_chunks)
            prompt = build_prompt(ex["question"], context)

            n_tokens = len(tokenizer(prompt, truncation=False)["input_ids"])
            chunks_requested = k
            chunks_used = len(used_chunks)

            inputs = tokenizer(
                prompt, truncation=True, max_length=MAX_INPUT_TOKENS, return_tensors="pt"
            ).to(device)
            output_ids = model.generate(**inputs, max_new_tokens=100)
            generated = tokenizer.decode(output_ids[0], skip_special_tokens=True)
            latency = time.time() - t0

            row = {
                "id": ex["id"],
                "k": k,
                "question": ex["question"],
                "generated": generated,
                "reference": ex["reference"],
                "em": exact_match(generated, ex["reference"]),
                "f1": f1_score(generated, ex["reference"]),
                "retrieval_hit": retrieval_hit(top_chunks, ex["reference"]) if k > 0 else 0,
                "retrieval_hit_in_used_context": retrieval_hit(used_chunks, ex["reference"]) if k > 0 else 0,
                "chunks_requested": chunks_requested,
                "chunks_used": chunks_used,
                "input_tokens": n_tokens,
                "truncated": int(chunks_used < chunks_requested),
                "latency_sec": latency,
            }
            rows.append(row)
            writer.writerow(row)
            csv_file.flush()  # make sure it's actually on disk, not just buffered

            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(frozen_sample)}")

    csv_file.close()
    return rows


def confidence_interval_95(values):
    values = np.array(values)
    n = len(values)
    if n < 2:
        return 0.0
    sem = np.std(values, ddof=1) / np.sqrt(n)
    return 1.96 * sem


def summarize_and_save(rows):
    # Rows were already written to RESULTS_CSV_PATH incrementally during
    # run_experiment(), one row at a time -- nothing left to save here.
    print(f"\nall {len(rows)} rows already saved to {RESULTS_CSV_PATH}")

    print(f"\n{'K':>4} | {'EM':>16} | {'F1':>16} | {'hit rate':>8} | {'avg chunks used':>15} | {'latency (s)':>16}")
    for k in K_VALUES:
        k_rows = [r for r in rows if r["k"] == k]
        em_vals = [r["em"] for r in k_rows]
        f1_vals = [r["f1"] for r in k_rows]
        lat_vals = [r["latency_sec"] for r in k_rows]
        hit_vals = [r["retrieval_hit"] for r in k_rows]
        avg_chunks_used = np.mean([r["chunks_used"] for r in k_rows])

        em_mean, em_ci = np.mean(em_vals), confidence_interval_95(em_vals)
        f1_mean, f1_ci = np.mean(f1_vals), confidence_interval_95(f1_vals)
        lat_mean, lat_ci = np.mean(lat_vals), confidence_interval_95(lat_vals)
        hit_mean = np.mean(hit_vals) if k > 0 else float("nan")

        print(f"{k:>4} | {em_mean:.4f}+/-{em_ci:.4f} | {f1_mean:.4f}+/-{f1_ci:.4f} | "
              f"{hit_mean:>8.3f} | {avg_chunks_used:>15.2f} | {lat_mean:.2f}+/-{lat_ci:.2f}")


if __name__ == "__main__":
    # IMPORTANT: redirect stdout only for this block, then always put it back,
    # even if something crashes. Permanently reassigning sys.stdout (without
    # restoring it) breaks print() in every cell that runs after this one in
    # a notebook -- that's what swallowed all the progress output last time.
    _original_stdout = sys.stdout
    sys.stdout = Tee(LOG_PATH)
    try:
        print(f"\n{'=' * 60}")
        print(f"run started: {datetime.now().isoformat(timespec='seconds')}")
        print(f"N_QUESTIONS={N_QUESTIONS}  K_VALUES={K_VALUES}  CHUNK_SIZE_WORDS={CHUNK_SIZE_WORDS}")
        print(f"results will be saved to: {RESULTS_CSV_PATH}")
        print(f"{'=' * 60}\n")

        sample = load_or_build_frozen_sample()
        results = run_experiment(sample)
        summarize_and_save(results)

        print(f"\nrun finished: {datetime.now().isoformat(timespec='seconds')}")
        print(f"full log saved to: {LOG_PATH}")
        print(f"results saved to: {RESULTS_CSV_PATH}")
    finally:
        sys.stdout = _original_stdout
