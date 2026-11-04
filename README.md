# GraphRAG Pipeline for Smart Retrieval

A local GraphRAG demonstration that turns source text into relationship triples, builds a directed knowledge graph, retrieves a multi-hop neighborhood, and produces a context-grounded answer. The project runs through `uv` and a local Ollama model. It uses no embedding model, vector database, cloud inference API, or external retrieval service.

The implementation targets the question pattern where the answer depends on relationships across several entities. In the included demo, the pipeline follows the connection from ChatGPT to OpenAI and then to Microsoft to answer a multi-hop investment question.

## Who This Is For

### Portfolio evaluators

Review the [Architecture](#architecture), [Design Decisions](#design-decisions), [Verified Run Evidence](#verified-run-evidence), and [Limitations](#limitations). Those sections identify the system boundary, the actual execution result, and the work that remains before production use.

### Hands-on users

Start with [Requirements](#requirements) and [Run the Demo](#run-the-demo). The [Custom Input](#custom-input), [Troubleshooting](#troubleshooting), and [Extension Paths](#extension-paths) sections explain how to operate and adapt the local CLI.

### Tutorial learners

Read [RAG and GraphRAG in This Project](#rag-and-graphrag-in-this-project) before [Implementation Walkthrough](#implementation-walkthrough). The examples use the exact components in `main.py` rather than abstract pseudocode.

## What the Pipeline Does

1. Reads either the built-in demo text or a plain-text file passed with `--file`.
2. Calls `qwen3.5:4b` through `ChatOllama` with `temperature=0`.
3. Prompts the model to emit JSON relationship triples in the form `(head, relation, tail)`.
4. Adds each triple to a `networkx.DiGraph` as a labeled directed edge.
5. Starts at a known entity, walks graph successors and predecessors with depth-limited DFS, and serializes discovered edges into graph context.
6. Sends only that graph context and the question to the same local model for answer synthesis.

The default run starts from `ChatGPT`, uses `max_depth=3`, and asks: `Which company invested in the company that built ChatGPT?`

## Architecture

```mermaid
flowchart LR
    Input[Source text] --> Extract[PromptTemplate + ChatOllama]
    Extract --> Parse[JsonOutputParser]
    Parse --> Graph[NetworkX DiGraph]
    Question[Question + starting entity] --> Walk[Bidirectional DFS]
    Graph --> Walk
    Walk --> Context[Deduplicated graph context]
    Context --> Answer[PromptTemplate + ChatOllama]
    Question --> Answer
    Answer --> Output[Grounded answer]
```

The same flow in text:

```text
source text
  -> local LLM extracts JSON triples
  -> labeled directed graph
  -> DFS over incoming and outgoing edges
  -> graph context string
  -> local LLM answers from that context
```

## RAG and GraphRAG in This Project

Retrieval-augmented generation, or RAG, gives a model selected context before it answers. A typical RAG system retrieves text chunks with embedding similarity. That approach works well when a question needs passages that are semantically similar to the query.

This project uses a graph instead of a vector index. The retrieval unit is a relationship triple:

```text
(Microsoft, invested in, OpenAI)
(OpenAI, created, ChatGPT)
```

Each entity becomes a graph node. Each relationship becomes a directed, labeled edge. A multi-hop question can then traverse explicit relationships instead of relying on text similarity. For the demo question, the relevant route is:

```text
Microsoft --invested in--> OpenAI --created--> ChatGPT
```

The final model call receives the edges found by traversal, not the original document. The answer prompt instructs the model to use only that context. This gives the example a clear boundary between extraction, retrieval, and generation.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `main.py` | CLI entry point and all pipeline stages. |
| `pyproject.toml` | Project metadata and direct dependencies. |
| `uv.lock` | Resolved dependency versions for repeatable environments. |
| `docs/design.md` | Compact design reference for the pipeline. |
| `LICENSE` | MIT license. |

## Requirements

- Linux, macOS, or Windows with a current `uv` installation.
- Python `3.13.13`, recorded in `.python-version`.
- A reachable local Ollama server.
- The locally installed Ollama model `qwen3.5:4b`.

Confirm the required model before running the application:

```bash
ollama list
```

The output must include `qwen3.5:4b`. This project intentionally does not substitute another model because extraction and answer quality depend on the model that produced the verified evidence below.

## Install

From the project root:

```bash
uv sync
```

`uv` installs the dependencies recorded in `uv.lock`. The lockfile currently resolves:

| Package | Verified locked version |
| --- | --- |
| Python | `3.13.13` |
| `langchain` | `1.3.12` |
| `langchain-core` | `1.4.9` |
| `langchain-ollama` | `1.1.0` |
| `networkx` | `3.6.1` |

The first environment setup can contact the package registry to obtain dependencies. Once the environment and Ollama model exist locally, model inference and graph retrieval stay on the local machine.

## Run the Demo

```bash
uv run main.py
```

The CLI prints five checkpoints:

1. Local model configuration.
2. Input text loading.
3. Extracted triples.
4. Graph nodes and labeled edges.
5. Retrieved graph context and the grounded answer.

The default input and question live in `DEFAULT_TEXT` and `DEFAULT_QUESTION` in `main.py`. The starting entity is `ChatGPT` in the CLI flow.

## Custom Input

Pass a plain-text file with `--file`:

```bash
uv run main.py --file path/to/source.txt
```

The program reads the entire file, strips leading and trailing whitespace, then sends the text to the extraction prompt. The current CLI still uses the default question and starting entity. To ask a different question, update `DEFAULT_QUESTION` and the `entity` value in `main.py`, then rerun the command.

Use text with explicit entities and relationships for the clearest result. For example:

```text
Company A acquired Company B. Company B developed Product C.
```

The graph can represent this as:

```text
Company A --acquired--> Company B --developed--> Product C
```

## Implementation Walkthrough

### 1. Local model setup

`setup_llm()` creates one `ChatOllama` instance with `model="qwen3.5:4b"` and `temperature=0`. The pipeline reuses that instance for extraction and answer synthesis. A zero temperature reduces sampling variation, but it does not guarantee identical output across model builds, Ollama versions, or hardware.

### 2. Triple extraction

`EXTRACTION_PROMPT` asks for a JSON list with the keys `head`, `relation`, and `tail`. `extract_triples()` composes:

```text
PromptTemplate -> ChatOllama -> JsonOutputParser
```

`JsonOutputParser` converts valid model JSON into Python data for graph construction. If parsing fails, the program logs the raw model output and parsing error, then re-raises `OutputParserException`. It does not invent fallback triples.

### 3. Knowledge graph construction

`build_graph()` creates a `networkx.DiGraph`. For each triple, it explicitly adds the head and tail nodes and adds an edge with the relation stored as the `label` attribute:

```text
head --[relation]--> tail
```

The graph keeps relation direction. `Microsoft invested in OpenAI` is distinct from `OpenAI invested in Microsoft`.

### 4. Multi-hop retrieval

`retrieve_context(graph, entity, max_depth=3)` uses depth-first search from the selected entity. It explores both `successors(node)` and `predecessors(node)` so it can find facts that point toward or away from the starting entity.

The function keeps a `visited` set to avoid recursive cycles and stores rendered facts in a set to avoid duplicate context strings. It sorts the final set before joining it with `. `, which makes context ordering stable for a fixed graph.

### 5. Grounded answer synthesis

`answer_question()` sends the retrieved context and question to `ANSWER_PROMPT`. The prompt directs the model to answer only from the supplied context and to state that it lacks enough information when the context cannot support an answer.

The prompt is a grounding instruction, not a programmatic citation or fact-checking system. Inspect the printed context and answer when you evaluate a run.

## Design Decisions

| Decision | Rationale | Trade-off |
| --- | --- | --- |
| Local `qwen3.5:4b` for both LLM steps | Keeps extraction and generation local and uses one verified model. | Small local models can emit malformed or incomplete triples. |
| `temperature=0` | Favors repeatable factual extraction over creative variation. | Model and runtime differences can still affect output. |
| `networkx.DiGraph` | Provides a small, inspectable graph for the tutorial. | A `DiGraph` keeps one edge per ordered node pair, so multiple relations between the same pair overwrite each other. |
| Bidirectional DFS | Finds incoming facts such as an investor and outgoing facts such as a product relation. | Dense graphs can collect noisy context as depth grows. |
| `max_depth=3` | Covers the default multi-hop route without expanding the graph indefinitely. | The value is fixed in the CLI and may miss longer routes. |
| No embeddings or vector database | Makes the retrieval rule transparent and keeps the dependency surface small. | The system cannot resolve unknown entity names through semantic similarity. |
| One source document in memory | Keeps the demonstration easy to inspect. | There is no chunking, persistence, or corpus-scale indexing. |

## Verified Run Evidence

The following standard output was captured from a fresh local run of:

```bash
uv run main.py
```

Run environment: Python `3.13.13`, `qwen3.5:4b`, `langchain-ollama 1.1.0`, and `networkx 3.6.1`.

```text
============================================================
GraphRAG Pipeline — Local Knowledge Graph + Multi-Hop QA
============================================================

[1/5] Loading LLM (qwen3.5:4b)...
  LLM ready

[2/5] Loading text...
  Text: OpenAI is an AI research company. Sam Altman is the CEO of OpenAI. OpenAI developed GPT-4, a large l...

[3/5] Extracting triples...
  Extracted 6 triples:
    (Sam Altman, is CEO of, OpenAI)
    (OpenAI, developed, GPT-4)
    (OpenAI, created, ChatGPT)
    (Microsoft, invested in, OpenAI)
    (GPT-4, successor to, GPT-3)
    (ChatGPT, built on, GPT-4)

[4/5] Building knowledge graph...
  Nodes (6): ['ChatGPT', 'GPT-3', 'GPT-4', 'Microsoft', 'OpenAI', 'Sam Altman']
  Edges (6):
    Sam Altman --[is CEO of]--> OpenAI
    OpenAI --[developed]--> GPT-4
    OpenAI --[created]--> ChatGPT
    GPT-4 --[successor to]--> GPT-3
    ChatGPT --[built on]--> GPT-4
    Microsoft --[invested in]--> OpenAI

[5/5] Multi-hop QA...
  Question: Which company invested in the company that built ChatGPT?
  Starting entity: ChatGPT
  Retrieved context: ChatGPT built on GPT-4. GPT-4 successor to GPT-3. Microsoft invested in OpenAI. OpenAI created ChatGPT. OpenAI developed GPT-4. Sam Altman is CEO of OpenAI
  Answer: Microsoft

============================================================
Done.
```

The block contains the program's captured standard output. Ollama client request logs can appear on standard error in some local environments, so they are not part of the application output shown here.

### What the Run Proves

- The installed local model produced six parseable triples from the default text.
- Graph construction created six named nodes and six labeled directed edges.
- Bidirectional traversal from `ChatGPT` recovered both `OpenAI created ChatGPT` and `Microsoft invested in OpenAI`.
- The final model response was `Microsoft`, which follows the retrieved graph context.

This is a functional smoke test, not a benchmark. It does not measure extraction precision, retrieval recall, answer accuracy across a dataset, latency, throughput, or behavior under malformed source documents.

## Reproducibility Checklist

Use this sequence to reproduce the documented result:

```bash
ollama list
uv sync --locked
uv run main.py
```

Before comparing your output with the evidence section, verify all of the following:

- `ollama list` includes `qwen3.5:4b`.
- `uv sync --locked` completes without changing the lockfile.
- The CLI reports six extracted triples for the default text.
- The CLI prints six graph nodes and answers `Microsoft`.

The graph retrieval is deterministic for a fixed triple list because it uses a set and sorted output. Triple extraction and answer synthesis remain model-dependent.

## Troubleshooting

### Ollama is unavailable

If the command cannot connect to `http://127.0.0.1:11434`, start the local Ollama service and rerun the command. Confirm that the service is listening before investigating the Python code.

### The required model is absent

Run `ollama list`. The project requires `qwen3.5:4b`; do not silently replace it with another model because the README evidence and prompts were validated with this model.

### Triple extraction raises a parsing error

The extraction model returned output that `JsonOutputParser` could not parse as JSON. The program logs the raw output and re-raises the exception. Inspect that raw output, shorten or clarify the source text, and rerun. The application intentionally does not create guessed triples after a parsing failure.

### The answer says there is not enough information

Inspect the printed `Retrieved context` line. The required relationship may be absent from the extracted graph, outside the configured depth, or expressed with an entity name that differs from the selected starting entity.

### A custom file produces weak triples

Use plain text with concise factual statements. Long, ambiguous, or pronoun-heavy passages make entity and relation extraction harder for a 4B model. Start with a small file, review the printed triples, then expand the input.

## Limitations

- The CLI hardcodes the demo question and starting entity. It does not derive an entity from a user question.
- The system has no entity linking, normalization, aliases, or spelling reconciliation.
- A `DiGraph` cannot retain multiple different labels for the same ordered node pair.
- The parser checks JSON syntax but does not perform semantic triple validation or confidence scoring.
- The final answer has no source citations, even though its prompt restricts it to retrieved context.
- The project stores no graph, documents, prompts, or run artifacts after the process exits.
- DFS can return increasingly broad context on dense graphs. There is no ranking, pruning, token budget, or reranking layer.
- The repository has no evaluation corpus or automated test suite for extraction quality, retrieval recall, groundedness, or regression behavior.
- The demonstrated result comes from one short, curated input. It should not be treated as a general quality metric.

## Extension Paths

Use the current project as a small, inspectable baseline. The following changes address the documented limitations without changing the core separation between extraction, retrieval, and generation:

1. Add `--question`, `--entity`, and `--max-depth` CLI arguments so users can query different graph neighborhoods.
2. Replace `DiGraph` with `MultiDiGraph` if the application must preserve multiple relationships between the same two entities.
3. Store source spans, document identifiers, and extraction timestamps on edges so answers can return provenance.
4. Split larger documents into chunks, persist the graph, and merge repeated entities before retrieval.
5. Add entity resolution and a graph-aware question parser to select a starting node from natural-language questions.
6. Create an evaluation set with expected triples, paths, and answers. Report extraction precision and recall separately from retrieval and generation quality.
7. Add context pruning or reranking for dense graphs before the final answer prompt.

## Privacy and Operating Boundary

All model calls in this implementation target the local Ollama server. The pipeline sends the input text and retrieved graph context to that local service. It does not call a hosted LLM API, embed text remotely, or use an external vector database.

Keep the source text on machines that meet your data-handling requirements. Local inference reduces third-party model exposure, but it does not replace access controls, disk encryption, logging policies, or review of the Ollama runtime configuration.

## License

This project is licensed under the [MIT License](LICENSE).

<p align="center">Made with ❤️ by Ahmad Mujtaba</p>
