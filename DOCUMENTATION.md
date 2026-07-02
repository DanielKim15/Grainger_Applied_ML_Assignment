# Design Decisions

**Grainger Applied ML LLM Exercise — verifying ESCI "E" labels**

## Goal

Fact-check whether query–product pairs labeled "E" (Exact) in the ESCI dataset genuinely meet the definition: the product is relevant to the query and satisfies **all** of the query's specifications. Where a pair fails that bar, rewrite the query so that this exact product would fully satisfy it.

---

## Approach — LLM as judge

**Options considered:** semantic similarity (embeddings), lexical matching (BM25), a hybrid of the two, LLM-as-judge.

**Chose:** LLM-as-judge.

**Why:**

- **Embedding similarity measures topical relatedness, not requirement satisfaction.** A query and product that conflict on a single specification — "king spread **without** pillow shams" vs. a set that **includes** shams — still embed almost identically, so exactly the mislabels this task targets are invisible to a similarity score. Embeddings are also weak on rare exact terms (e.g., a niche brand term like "Cassapa Motor" or a specific part number).
- **BM25 is a bag-of-words term-overlap score.** It handles rare exact terms well, but it has no notion of meaning or negation — "with pillow shams" and "without pillow shams" score nearly the same — and no mechanism for verifying that _all_ specifications are satisfied.
- **A hybrid inherits the core limitation of both:** they produce relevance _scores_, while this task needs a _verification judgment_ (does this product satisfy every spec?) plus a query rewrite, which scoring methods cannot generate.
- **An LLM handles sequential text and context well.** It can reason over negation, check specifications one by one, and produce the rewritten query in the same call. At this dataset size, per-row inference cost is acceptable.

**Tradeoff accepted:** heavier per row than a scoring method, and the judge itself can misclassify — which motivates the improvement directions at the end of this document.

---

## Architecture — single model

**Options considered:** (a) one model handles classification and rewrite for every row; (b) a two-model cascade — a small model classifies every row, and rows it marks as failing are escalated to a larger model for re-evaluation and rewrite.

**Chose:** (a) a single model (Gemma 4 12B).

**Why:**

- **Faster in practice.** In initial testing, the single 12B model completed the workload faster end-to-end than the cascade.
- **More memory-efficient locally.** On cloud infrastructure, the two models could live on separate instances with separate memory pools. On one laptop they share a single pool of unified memory, so the cascade means holding (or repeatedly swapping) two models at once — inflating the footprint well past what a single model needs.
- **The cascade's escalation rule caps accuracy.** Only rows the small model flagged as _failing_ were re-checked; rows it incorrectly _passed_ were never re-examined. Precision on exactly the cases this task targets (mislabeled "E"s) was therefore bounded by the small model's false-pass rate.

**Tradeoff accepted:** every row pays the 12B's inference cost, including easy rows a smaller model could have handled.

---

## System prompt design

Four deliberate elements, separated with XML-style tags (`<Task>`, `<...example>`, `<output>`) so the model cannot confuse instruction with example:

1. **Role assignment** ("Technical Product Specialist at Grainger") — primes domain-relevant knowledge, tone, and vocabulary from pretraining.
2. **Step-by-step task instructions** — a short, explicit plan with no filler improves instruction-following.
3. **Positive _and_ negative few-shot examples** — the positive examples show the target behavior; the negative examples act as explicit guardrails on what a bad output looks like (e.g., a verbose, description-style rewrite), which keeps the model from overreaching.
4. **Explicit output specification** — an output block in the prompt, reinforced by the Pydantic schema at generation time.

---

## Model selection — Gemma 4 12B

**Options considered:** Qwen 3.5 4B, Gemma 4 E4B, Gemma 4 12B.

**Chose:** Gemma 4 12B, 4-bit quantized, served via Ollama.

**Why:**

- **Best quality of the candidates.** In side-by-side testing, the 12B produced better results and followed instructions more reliably than the E4B and the Qwen 4B, while remaining fast enough for the workload.
- **Fits the memory budget.** The 4-bit quantized weights load at roughly 6–7 GB, comfortable on a 16 GB machine once the context window is capped (see parameters below). The model's hybrid attention design — interleaved local sliding-window and global layers — is built for a low memory footprint at long context.
- **Fast time-to-first-token.** TTFT was near-instant in testing, and end-to-end speed was comparable to the 4B-class alternatives despite the size difference. Gemma 4 also ships multi-token-prediction drafters aimed at reducing latency.
- **Architecture background:** the 12B is the "Unified," encoder-free member of the Gemma 4 family — the vision encoder is replaced by a ~35M-parameter embedding module, and all modalities flow through a single decoder-only transformer. This pipeline is text-only, so those multimodal properties are context rather than the selection reason; the practical reasons above are.

References: [Gemma 4 12B model card (Hugging Face)](https://huggingface.co/google/gemma-4-12B) · [Gemma 4 12B Developer Guide (Google)](https://developers.googleblog.com/gemma-4-12b-the-developer-guide/) · [Ollama library page](https://ollama.com/library/gemma4:12b)

---

## Structured output — Pydantic schema

**Options considered:** (a) free-text LLM response parsed with regex/string-matching; (b) ask for JSON in the prompt and `json.loads` it; (c) enforce a Pydantic schema passed to Ollama's `format` parameter.

**Chose:** (c) — a Pydantic model (`EvaluationResult`) with `meets_spec` and `query_rewrite` fields, enforced at generation time.

**Why:** guarantees a valid, typed object every row instead of hoping the model formats correctly. Parsing failures become impossible rather than something to catch per row, which keeps the loop clean and the output table well-formed.

**Tradeoff accepted:** slightly more rigid — the model cannot add commentary outside the schema, and a malformed generation errors rather than degrading gracefully. Acceptable here, since strict uniform output is the goal.

---

## Runtime — Ollama

**Options considered:** Hugging Face Transformers, building from the source repository, Ollama.

**Chose:** Ollama.

**Why:** the assignment's reference environment is a 16 GB MacBook, and Ollama ships 4-bit quantized builds that run well on Apple Silicon unified memory with minimal setup. The other reason is that finetuning is not needed for this task, so the hugging face transformers/PEFT packages adds no value here. In this case the Ollama's simpler path is the better choice.

---

## Key parameters

- **`temperature = 0.2`** — classification benefits from near-deterministic output, but the same call also generates the query rewrite, so a small amount of sampling freedom is kept rather than forcing it to 0.
- **`num_ctx = 10K`** — Ollama pre-allocates the KV cache for the _configured_ context window at load time, regardless of how long the actual prompt is, and the buffer grows linearly with `num_ctx`. Left at the model's default, total memory reached ~12 GB in testing (≈6–7 GB of weights plus several GB of KV pre-allocation) — and at the model's full 256K window it would not fit on this machine at all. Capping `num_ctx` at 10K holds the KV buffer at ~1.8 GB, for a total footprint of roughly 8–9 GB. Input length makes this safe: product text is capped at 2,000 characters (~500–700 tokens), so 10K leaves generous headroom.
- **`think` disabled** — Gemma 4 has configurable thinking modes. With thinking enabled, the 24-row run took ~1 hour; with it disabled, ~2.5 minutes with comparable results. It is turned off.
- **`keep_alive = "59m"`** — keeps the model resident in memory between rows, so per-row calls do not pay a model-reload cost.

---

## Future improvements

Two complementary directions — the first improves the system _before_ deployment (compile-time, zero runtime cost), the second verifies outputs _during_ the run (run-time, catches residual errors). They are layers, not alternatives.

### 1. Offline — prompt optimization with DSPy + GEPA (compile-time)

**Goal:** replace manual prompt tweaking with a systematic search over prompt candidates against a golden dataset, to improve classification accuracy and rewrite quality.

**Design:** DSPy replaces hand-written prompt strings with typed signatures (explicit inputs and outputs). GEPA (Genetic-Pareto) is the optimizer: an asymmetric teacher/student loop that mutates and selects prompt candidates using LLM-based reflection.

**Build plan:** hand-grade a golden dataset of ~20–50 examples, including edge cases. The local student model (Gemma 4 12B) runs the pipeline; when it fails an example, a stronger teacher/reflection model (via API) reads the failure, diagnoses the root cause (e.g., "the model did not check the bullet points for dimensions"), and rewrites the instructions to prevent that class of error. GEPA maintains a Pareto front of diverse successful prompts, so a prompt tuned for hardware queries does not silently break bedding queries.

**Why this approach:**

- Ends prompt "whack-a-mole" — hand-fixing one edge case often breaks another; optimizing against the whole golden set balances them.
- Model resilience — if the local model is swapped later, the pipeline can be re-optimized for the new model rather than hand-rewriting prompts.
- Sample-efficient — a modest golden set is enough to drive meaningful optimization.

**Downsides / open issues:**

- Development overhead: moving from prompt strings to DSPy signatures and pipelines has a learning curve.
- The optimization phase requires a stronger external model (API cost), even though the runtime pipeline stays fully local.
- The classification half has a clean metric (accuracy/F1 against the golden labels). Scoring _rewrite quality_ automatically is harder — it needs either human grading or a judge model, which reintroduces the problem of trusting a model's opinion of a model.

### 2. Online — a second verification judge (run-time)

**Goal:** catch individual bad outputs as they are produced, rather than only improving average quality ahead of time.

**Design:** Judge #1 performs the classification and rewrite, and additionally outputs its reasoning. Judge #2 reads that reasoning and evaluates whether it is sound and applied the correct criteria. If not, feedback loops back to Judge #1 with what to fix and the row is retried — capped at 5 retries before moving on, to prevent infinite loops.

**Required change:** the current Pydantic schema has no reasoning field; adding one is a prerequisite so Judge #2 has something to evaluate.

**Downsides / open issues:**

- Adds latency (worst case ~6× on a fully retried row) and memory.
- On a single local device, both judges share unified memory — the same constraint that ruled out the two-model cascade above.
- If Judge #2 is the same model as Judge #1, they share blind spots and verification gains are limited. A different (ideally stronger) verifier is preferable, which raises the memory issue again.
