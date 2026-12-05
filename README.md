# How Much Context Does RAG Need?

Code for the MIA 5150 final project. Studies the effect of retrieval depth
(K = 0, 1, 3, 5, 10) on RAG question-answering performance using Natural
Questions, Sentence-Transformers + FAISS retrieval, and FLAN-T5-small
generation. This README matches the submitted final report
(`MEM5150_Group_5_Final_Project_Report.pdf`) section by section.

> **Note on this repository link: 
> https://github.com/khajanoor/How-Much-Context-Does-RAG-Need.git

## Reproducing Table 1 (main results)

Table 1 reports EM, F1, retrieval hit rate, average input tokens, latency,
and truncation rate across all five K values.

1. Install dependencies:
   ```
   pip install datasets sentence-transformers faiss-cpu transformers beautifulsoup4 matplotlib numpy
   ```
2. Run the main experiment:
   ```
   python nq_eval_pipeline.py
   ```
   Default config: `N_QUESTIONS = 500`, `K_VALUES = [0, 1, 3, 5, 10]`,
   `CHUNK_SIZE_WORDS = 25`. Produces `nq_results_chunk25.csv` (one row per
   question per K) and `run_log_chunk25.txt`.

   **Latency specifically:** the report's Table 1 latency column
   (0.154s-1.052s) is from a **local CPU run**, not the faster GPU run used
   for other validation during development (~0.18-0.28s/question on a Colab
   T4). To reproduce Table 1's exact latency figures, run the pipeline on
   CPU only (no GPU runtime); EM, F1, hit rate, tokens, and truncation rate
   are identical regardless of CPU or GPU, since generation is
   deterministic -- only wall-clock timing differs.

3. EM, F1, hit rate (%), and the `Trunc. (%)` column are printed directly by
   `nq_eval_pipeline.py`'s summary table. The `Tokens` column (average input
   length per K) is not currently printed by any script -- compute it as the
   mean of the `input_tokens` column in `nq_results_chunk25.csv`, grouped by
   `k`.
4. Build the report's figures:
   ```
   python plot_results.py nq_results_chunk25.csv
   ```
   Produces `em_vs_k.png`, `f1_vs_k.png`, `retrieval_hit_vs_k.png`,
   `latency_vs_k.png`, and `tradeoff_f1_latency.png` (Figures 1 and 2 in the
   report).

## Reproducing Table 2 (conditional EM)

Table 2 reports Exact Match restricted to questions where the reference
answer was actually present in the context supplied to the model, for
K = 1, 3, 5, 10. This is a different slice of the same results file, not a
separate experiment:
```
python conditional_em_analysis.py nq_results_chunk25.csv
```
This uses the `retrieval_hit_in_used_context` column already logged per
row by `nq_eval_pipeline.py` (whether the answer's text survived the
token-budget context-fitting step), filtered to rows where that column is 1,
then computes EM within that subset.

## Preliminary/pilot experiments (Section 4.4 of the report)

The 1-question feasibility test, the 50-question pilot, and the 100-word
vs. 50-word passage-size comparison referenced in Section 4.4 were produced
by running the same two scripts with `N_QUESTIONS` and `CHUNK_SIZE_WORDS`
changed at the top of `nq_eval_pipeline.py`. As the report notes, these
changes were made together rather than as an isolated ablation, so this is
not a controlled passage-size comparison -- reproducing it reproduces the
same pilot numbers, not a clean ablation.

## Reproducibility notes

- **Random seeds:** as stated in the report (Section 4.1), no random seed
  was explicitly set. Generation uses greedy decoding (deterministic, no
  sampling), and the 500-question sample is deterministic given Natural
  Questions' fixed validation-split streaming order. The exact question IDs
  used are frozen in `frozen_sample_ids.json` and should be included in the
  repository so a re-run uses the identical sample rather than relying on
  stream-order reproducibility alone.
- **Hardware:** the report's Table 1 is from a CPU run (see above); earlier
  development and validation also used a Colab T4 GPU. Both produce
  identical EM/F1/hit-rate/token/truncation numbers; only latency differs.
- **Determinism check:** the full 500-question experiment was run more than
  once during development and produced identical EM/F1 results to three
  decimal places each time, confirming no hidden non-determinism in the
  pipeline.

## Files

| File | Purpose |
|---|---|
| `nq_eval_pipeline.py` | Main experiment: retrieval + generation + scoring across all K |
| `plot_results.py` | Builds Figures 1-2 from a results CSV |
| `conditional_em_analysis.py` | Reproduces Table 2 (conditional EM) from a results CSV |
| `check_context_size.py` | Quick real-tokenizer check of token counts per K (no model download needed) |
| `frozen_sample_ids.json` | The exact 500 question IDs underlying Table 1 and Table 2 |
| `nq_results_chunk25.csv` | Full per-question results underlying both tables |
| `run_log_chunk25.txt` | Full run log, including the printed summary table |

## Known limitations (see report Section 6 for full discussion)

Retrieval is scoped to each question's own single source document, not an
open-domain shared corpus -- a deliberate design choice for feasibility
within the course timeline, documented as a limitation in the report rather
than a bug. Only the first annotated short answer is used as the reference,
which may penalize valid alternative phrasings; hit rate and conditional EM
both use case-insensitive substring containment, which measures answer
presence rather than semantic relevance.
