# AGENTS.md

Project context for AI assistants (Claude Code, Codex, Cursor, etc.).

## Goal

Learning project: the owner is learning how to build RAG on local models.
Understanding matters more than performance or production quality.

- The harness is written from scratch as small, readable functions (one RAG step = one function).
  No LangChain/LlamaIndex unless the owner asks for them.
- When making changes, explain *why* things work the way they do.
- Simplicity over optimization. Report measurements honestly and label estimates as estimates.

## Learning plan

Work follows [LEARNING_PLAN.md](LEARNING_PLAN.md), one stage per session.
At the start of a session, check the **Progress** table and the previous stages' **Notes**.
When a stage ends, follow "Ending a stage" in that file.

## Environment

- WSL2 (Ubuntu 26.04), systemd enabled
- CPU: Intel i7-8665U (4 cores / 8 threads). **No usable GPU; everything runs on CPU.**
- RAM available to WSL: ~11 GB (set in `.wslconfig`)
- Python 3.14 (installed)
- `jq` is installed (handy for inspecting Ollama API responses)
- Ollama runs as a systemd service, API at `http://localhost:11434`

## Models (chosen and pulled)

| Role | Model |
|---|---|
| Medium LLM (default) | `qwen2.5:3b` |
| Small LLM | `qwen2.5:1.5b` |
| Embedder | `nomic-embed-text` (768 dimensions) |
| Alternative embedder | `bge-m3` (1024 dimensions, better for Polish, ~1.5× slower) |

Don't suggest 7B+ models. The owner deliberately chose small and medium ones.
Switching the embedder requires rebuilding the vector database (vector dimensions differ).

## Conventions

- `bench/` uses only the standard library (urllib), with no dependencies.
- Vector database: Chroma in file mode, stored in `chroma_db/` (git-ignored).
- LLM benchmarks must bypass Ollama's prompt prefix cache (unique prompt prefix);
  otherwise prompt-processing speed comes out inflated.
