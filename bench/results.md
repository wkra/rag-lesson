# Benchmark results

## LLM (averages over warm-model runs)

| Model | Load (cold start) | Prompt (tok/s) | Generation (tok/s) | Answer time |
|---|---|---|---|---|
| `qwen2.5:1.5b` | 2.1 s | 70 | 16.5 | 5.0 s |
| `qwen2.5:3b` | 4.4 s | 27 | 8.6 | 12.0 s |

RAG prompt: ~283 tokens.

## Embedder

| Model | Dimensions | Cold start | Chunks | Time | Per chunk |
|---|---|---|---|---|---|
| `nomic-embed-text` | 768 | 0.6 s | 30 | 4.5 s | 151 ms |

## Answers (for quality review)

### Question 1: How many days per week can I work remotely, and how much is the allowance?

**`qwen2.5:1.5b`:**

> You can work remotely for a maximum of 3 days per week, and the allowance is 150 PLN per month.

**`qwen2.5:3b`:**

> You can work remotely for a maximum of 3 days per week. The allowance is 150 PLN per month.

### Question 2: Does the employer reimburse internet costs?

**`qwen2.5:1.5b`:**

> I don't know based on the documents.

**`qwen2.5:3b`:**

> I don't know based on the documents.
