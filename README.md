# rag-lesson

A project for learning RAG (Retrieval-Augmented Generation) with local models,
with no cloud and no GPU. Models run in [Ollama](https://ollama.com), and the
harness (the code that drives the whole process) is written from scratch in
Python so every step is visible.

## How RAG works

```
INDEXING (once):
  documents → split into chunks → embedder → vectors → vector database

QUERY (every time):
  question → embedder → vector → vector database → closest chunks (text)
           → prompt: chunks + question → LLM → answer
```

| Component | Role | Here |
|---|---|---|
| LLM | reads the chunks and writes the answer | `qwen2.5:3b` (medium), `qwen2.5:1.5b` (small) |
| Embedder | turns text into a vector of meaning | `nomic-embed-text` |
| Vector database | finds the chunks closest to the question | Chroma (`chroma_db/` folder) |
| Runtime | runs the models | Ollama (`localhost:11434`) |
| Harness | drives the whole process | Python scripts in this repo |

## Requirements

- Linux / WSL2, Python 3.12+
- Ollama with these models pulled:

```bash
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Check with `ollama list` and `curl localhost:11434/api/version`.

## Model benchmark

```bash
python3 bench/benchmark.py
```

The script gives each model the same RAG prompt (~280 tokens of context plus
a question) and measures speed. The report, including the answers, goes to
[bench/results.md](bench/results.md). It needs only the Python standard library.

Results on the reference hardware (i7-8665U, CPU only, 11 GB RAM in WSL):

| Model | Generation | Prompt processing | RAG answer |
|---|---|---|---|
| `qwen2.5:1.5b` | ~17–20 tok/s | ~70–85 tok/s | ~5–6 s |
| `qwen2.5:3b` | ~8.5–10 tok/s | ~27–36 tok/s | ~12–14 s |
| `nomic-embed-text` | ~150–300 ms / chunk | | |
| `bge-m3` (for comparison) | ~270 ms / chunk | | |

Ranges come from repeated runs; a laptop CPU throttles as it heats up.

On CPU, most of the time goes to processing the context, not to generating
the answer. Fewer, more relevant chunks mean a faster answer.

## Usage

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python rag.py index                      # (re)build chroma_db/ from docs/, prints timings
.venv/bin/python rag.py search "<query>" [--k 5]   # top-k chunks with source and distance
.venv/bin/python rag.py ask "<question>" [--k 3] [--model qwen2.5:3b] [--show-prompt]
```

`index` embeds every chunk once with `nomic-embed-text` and stores it in Chroma; `search`
embeds only the question. Changing the embedder means re-running `index`.

`ask` is the full RAG flow: the harness retrieves the top-k chunks, puts them in the prompt with
the question, and streams the LLM's answer. It then lists the chunks it sent (from the harness,
not from the model) and the timings. `--show-prompt` prints the exact prompt. If the answer is not
in the context, the model should reply "I don't know based on the handbook." A `cached` count above 0
means Ollama reused part of a previous prompt, so that run's prompt time is not representative.

## Lab scripts

Small, self-contained experiments from the learning stages (standard library only).

```bash
python3 lab/01_embeddings.py matrix [model]               # similarity matrix of sample sentences
python3 lab/01_embeddings.py search [model] [--no-prefix] # semantic vs keyword search
```

`model` defaults to `nomic-embed-text`; try `bge-m3` to compare.

```bash
python3 lab/02_chunking.py stats                          # chunk count and lengths per strategy
python3 lab/02_chunking.py show vacation.md fixed-200-0   # print the chunks of one document
python3 lab/02_chunking.py search "<query>" [--prefix]    # top results for every strategy
```

## Structure

```
rag-lesson/
├── bench/
│   ├── benchmark.py    # model speed benchmark
│   └── results.md      # latest report
├── docs/               # source documents (fictional company handbook)
├── lab/
│   ├── 01_embeddings.py # Stage 1: embeddings, cosine similarity, brute-force search
│   └── 02_chunking.py   # Stage 2: chunking strategies compared
├── rag/                # the harness library
│   ├── chunking.py     # loading documents, splitting into chunks with metadata
│   ├── embeddings.py   # embed() via Ollama, cosine()
│   ├── generate.py     # prompt template, streaming chat call to Ollama
│   └── store.py        # Chroma collection: rebuild, open, top-k search
├── chroma_db/          # the vector database (git-ignored, rebuilt by `rag.py index`)
├── rag.py              # CLI: index, search, ask
├── AGENTS.md           # context for AI assistants
├── LEARNING_PLAN.md    # stages of the course and progress
├── README.md
└── requirements.txt    # chromadb (only needed for rag.py; bench/ and lab/ are stdlib)
```

The learning path is described in [LEARNING_PLAN.md](LEARNING_PLAN.md).

