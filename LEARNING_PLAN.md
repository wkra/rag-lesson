# Learning plan

A step-by-step path from "what is an embedding" to a working, measured RAG system,
built from scratch on local models (CPU only).

**Each stage is designed to be done in a fresh AI session.** Everything a session
needs to know lives in this repo (this file, `AGENTS.md`, the code), not in chat history.

## How to run a stage

1. Start a new session in the repo.
2. Paste the stage's **Start prompt**.
3. Work through the tasks. The goal is understanding, so ask "why" freely.
4. Before closing the session, ask the assistant to **end the stage** (see below).

### Ending a stage (for the assistant)

- Check every item in **Done when**.
- Set the stage status in the table below to `done`.
- Fill in the stage's **Notes** with a short handoff (3–6 bullets): what was built,
  key findings and numbers, decisions made, anything left open.
  The next session relies on these notes, so keep them concrete.
- Update `README.md` if the structure or usage changed.
- Propose a commit. Don't commit without the owner's OK.

## Progress

| # | Stage | Status |
|---|---|---|
| 0 | Environment and model benchmark | done |
| 1 | Embeddings and similarity by hand | todo |
| 2 | Documents and chunking | todo |
| 3 | Vector database (Chroma) | todo |
| 4 | Full RAG pipeline | todo |
| 5 | Evaluation | todo |
| 6 | Retrieval improvements | todo |
| 7 | Tool calling and agentic RAG (optional) | todo |

---

## Stage 0: Environment and model benchmark

**Status:** done

**Notes:**
- Ollama 0.40.18 runs as a systemd service in WSL2; CPU only, ~11 GB RAM.
- Models: `qwen2.5:1.5b`, `qwen2.5:3b`, `nomic-embed-text`, `bge-m3`.
- `bench/benchmark.py` measures load, prompt-processing and generation speed. It must
  bypass Ollama's prefix cache, or prompt speed comes out inflated.
- Key finding: on CPU, reading the context costs more than writing the answer
  (`qwen2.5:3b`: ~27–36 tok/s prompt vs ~8.5–10 tok/s generation). Keep the context small.
- English prompts use ~1/3 fewer tokens than the Polish equivalent, so answers are faster.

---

## Stage 1: Embeddings and similarity by hand

**Goal:** understand what an embedding is and how semantic search works,
with no vector database, just the Ollama API and plain Python.

**Concepts:** embedding vector, dimensions, cosine similarity, semantic vs keyword search.

**Tasks:**
- `lab/01_embeddings.py`: embed a handful of sentences with `nomic-embed-text`.
- Implement cosine similarity yourself (no numpy) and print a similarity matrix.
- Include pairs that share meaning but no words, and pairs that share words but not meaning.
- Brute-force "search": embed a query, rank ~10 sentences by similarity.
- Compare with naive keyword matching on the same query.
- Optional: run the same comparison with `bge-m3` and see whether the ranking changes.

**Done when:**
- The script prints a readable similarity matrix and a ranked search result.
- The owner can explain why "I forgot my password" lands close to "how to reset login credentials".

**Start prompt:**
> Read AGENTS.md and LEARNING_PLAN.md. We're starting Stage 1 (Embeddings and similarity by hand).
> Guide me through it step by step and explain each concept before writing code.

**Notes:** _(filled in at the end of the stage)_

---

## Stage 2: Documents and chunking

**Goal:** turn raw documents into chunks that retrieval can work with, and see
how chunking choices affect what gets found.

**Concepts:** chunk size, overlap, splitting by characters vs paragraphs vs sentences,
metadata (source file, position).

**Tasks:**
- Create `docs/` with 4–6 sample documents in English (e.g. a fictional company handbook:
  remote work, IT support, vacation, expenses, onboarding). Make some facts appear in only one place.
- `rag/chunking.py`: at least two strategies (fixed size with overlap; by paragraph).
- Every chunk carries metadata: `source`, `chunk_index`.
- A small script that prints chunk stats (count, min/avg/max length) per strategy.
- Reuse Stage 1's brute-force search to see how chunk size changes the top results.

**Done when:**
- `docs/` exists and both chunking strategies run.
- The owner has seen a case where a bad chunk size cuts the answer in half.

**Start prompt:**
> Read AGENTS.md and LEARNING_PLAN.md (including the notes from earlier stages).
> We're starting Stage 2 (Documents and chunking). Guide me step by step.

**Notes:** _(filled in at the end of the stage)_

---

## Stage 3: Vector database (Chroma)

**Goal:** store embeddings persistently and query them efficiently, replacing the
brute-force search.

**Concepts:** vector database, collection, persistent storage, top-k, distance metrics,
why the database is tied to one embedder.

**Tasks:**
- Set up `.venv` and `requirements.txt` (`chromadb`, `ollama`).
- `rag/store.py`: create or open a persistent collection in `chroma_db/`, add chunks
  with embeddings from `nomic-embed-text` and their metadata.
- `rag.py index`: (re)build the index from `docs/`. Measure and print the indexing time.
- `rag.py search "<query>"`: print the top-k chunks with source and distance.
- Look inside `chroma_db/` to see what is actually stored on disk.

**Done when:**
- Indexing and search work from the CLI.
- Deleting `chroma_db/` and re-running `index` rebuilds the same results.

**Start prompt:**
> Read AGENTS.md and LEARNING_PLAN.md (including the notes from earlier stages).
> We're starting Stage 3 (Vector database). Guide me step by step.

**Notes:** _(filled in at the end of the stage)_

---

## Stage 4: Full RAG pipeline

**Goal:** connect retrieval to the LLM and get grounded answers with sources.

**Concepts:** prompt template, context assembly, grounding, "I don't know" behavior,
citing sources, streaming output.

**Tasks:**
- `rag/generate.py`: build the prompt from the retrieved chunks and the question, call the LLM.
- `rag.py ask "<question>"`: retrieve, generate, and print the answer plus its sources.
- Stream tokens as they arrive. On CPU this makes a big difference to how the wait feels.
- Flags: `--model` (1.5b vs 3b), `--k` (number of chunks), `--show-prompt` (debug).
- Try questions that are answerable, unanswerable, and spread across two documents.

**Done when:**
- `ask` answers correctly from the docs and refuses when the answer isn't there.
- The owner has looked at the full prompt with `--show-prompt` and understands every part.

**Start prompt:**
> Read AGENTS.md and LEARNING_PLAN.md (including the notes from earlier stages).
> We're starting Stage 4 (Full RAG pipeline). Guide me step by step.

**Notes:** _(filled in at the end of the stage)_

---

## Stage 5: Evaluation

**Goal:** stop judging by feel. Measure retrieval and answers so changes can be compared.

**Concepts:** test set, retrieval hit rate / recall@k, answer correctness,
latency, the trade-off between quality and speed.

**Tasks:**
- `eval/questions.json`: 15–20 questions, each with the expected answer and the source
  document it should come from. Include some unanswerable ones.
- `eval/run_eval.py`: for each question, check whether the right source is in the top-k
  (retrieval) and whether the answer contains the expected facts (simple string or keyword checks).
- Report a table: hit rate, correct answers, correct refusals, average latency.
- Compare at least: `qwen2.5:1.5b` vs `qwen2.5:3b`, k = 2 vs 4, two chunk sizes.

**Done when:**
- One command produces a comparable report.
- The notes record which configuration wins and by how much.

**Start prompt:**
> Read AGENTS.md and LEARNING_PLAN.md (including the notes from earlier stages).
> We're starting Stage 5 (Evaluation). Guide me step by step.

**Notes:** _(filled in at the end of the stage)_

---

## Stage 6: Retrieval improvements

**Goal:** improve retrieval quality and prove it with the Stage 5 evaluation.

**Concepts:** hybrid search (BM25 + vectors), metadata filtering, query rewriting,
conversation history (follow-up questions).

**Tasks** (pick 2–3; measure each against the Stage 5 baseline):
- Hybrid search: a simple BM25 written by hand, merged with vector results (e.g. reciprocal rank fusion).
- Metadata filters: restrict the search to one document or category.
- Query rewriting: let the LLM rephrase a vague question before retrieval. Note the extra latency.
- Chat mode: keep history so follow-ups like "and what about vacation?" work.

**Done when:**
- Each improvement has before/after numbers from the evaluation.
- The notes say what was worth it on this hardware and what wasn't.

**Start prompt:**
> Read AGENTS.md and LEARNING_PLAN.md (including the notes from earlier stages).
> We're starting Stage 6 (Retrieval improvements). Guide me step by step.

**Notes:** _(filled in at the end of the stage)_

---

## Stage 7: Tool calling and agentic RAG (optional)

**Goal:** see the difference between a harness that always retrieves and a model
that decides when and what to search.

**Concepts:** tool calling, the harness executing tools, the agent loop,
the limits of small models.

**Tasks:**
- Expose `search_docs(query)` as a tool via Ollama's tool-calling API.
- Write the loop yourself: model → tool call → harness runs search → result back to model → answer.
- Compare against Stage 4 using the Stage 5 evaluation: quality, latency, failure modes.
- Optional: rebuild the pipeline in LlamaIndex or LangChain (~20 lines) and identify which
  of your own functions each abstraction replaces.

**Done when:**
- The agent loop works for simple questions.
- The notes record honestly how well a 1.5–3B model handles tool calling.

**Start prompt:**
> Read AGENTS.md and LEARNING_PLAN.md (including the notes from earlier stages).
> We're starting Stage 7 (Tool calling and agentic RAG). Guide me step by step.

**Notes:** _(filled in at the end of the stage)_
