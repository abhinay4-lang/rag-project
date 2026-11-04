# GraphRAG Pipeline — Design Doc

## Goal
Build a local, fully offline GraphRAG pipeline: triple extraction → knowledge graph → multi-hop retrieval → grounded answer, running entirely on `qwen3.5:4b` via Ollama.

## System Architecture

```
Input text → LLM (qwen3.5:4b) → JSON triples → NetworkX DiGraph
                                                      ↓
User question → [entity name] → DFS (depth=3) → context string
                                                      ↓
                                    LLM (qwen3.5:4b) → grounded answer
```

## Components

### LLM
`ChatOllama(model="qwen3.5:4b", temperature=0)` — single instance for extraction + generation.

### Triple Extraction
`PromptTemplate` + `JsonOutputParser` + LLM → `list[{"head", "relation", "tail"}]`. On an `OutputParserException`, the pipeline logs the raw model output and exception, then propagates the failure without creating fallback triples.

### Graph Construction
`nx.DiGraph()`. Explicit `add_node` calls for each head and tail, then `add_edge(head, tail, label=relation)` per triple.

### Multi-Hop Retrieval
DFS over both successors and predecessors up to `max_depth=3`. Collects `"{head} {relation} {tail}"` strings.

### Answer Synthesis
`PromptTemplate` + LLM, fed context + question. Instructed to answer only from context.

## CLI
`uv run main.py [--file path]`. Default demo text + question "Which company invested in the company that built ChatGPT?"

## Constraints
- No external API calls
- No embedding/vector search
- No unsloth (inference-only)
- No retry/telemetry beyond single try/except on JSON parse
