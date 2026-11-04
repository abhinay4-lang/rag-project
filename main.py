import argparse
import logging
from pathlib import Path

import networkx as nx
from langchain_ollama import ChatOllama
from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

DEFAULT_TEXT = (
    "OpenAI is an AI research company. "
    "Sam Altman is the CEO of OpenAI. "
    "OpenAI developed GPT-4, a large language model. "
    "OpenAI created ChatGPT, a conversational AI assistant. "
    "Microsoft invested $13 billion in OpenAI. "
    "GPT-4 is a successor to GPT-3. "
    "ChatGPT is built on GPT-4."
)

DEFAULT_QUESTION = "Which company invested in the company that built ChatGPT?"

EXTRACTION_PROMPT = PromptTemplate(
    template="""You are a knowledge graph extraction system. Extract all entities and their relationships from the text below.

Return ONLY a JSON list of objects. Each object must have exactly three keys: "head", "relation", "tail". No markdown, no code fences, no explanation.

Example:
[{{"head": "OpenAI", "relation": "developed", "tail": "GPT-4"}}, {{"head": "Microsoft", "relation": "invested in", "tail": "OpenAI"}}]

Text:
{text}""",
    input_variables=["text"],
)

ANSWER_PROMPT = PromptTemplate(
    template="""You are a question-answering system. Answer the question based only on the context provided. If the context does not contain enough information, say "I don't have enough information."

Context:
{context}

Question:
{question}

Answer:""",
    input_variables=["context", "question"],
)


def setup_llm():
    return ChatOllama(model="qwen3.5:4b", temperature=0)


def load_text(file_path=None):
    if file_path:
        return Path(file_path).read_text().strip()
    return DEFAULT_TEXT


def extract_triples(llm, text):
    extraction_chain = EXTRACTION_PROMPT | llm | JsonOutputParser()
    try:
        return extraction_chain.invoke({"text": text})
    except OutputParserException as error:
        log.error("  Raw model output: %s", error.llm_output)
        log.error("  Triple extraction failed: %s", error)
        raise


def build_graph(triples):
    graph = nx.DiGraph()
    for triple in triples:
        graph.add_node(triple["head"])
        graph.add_node(triple["tail"])
        graph.add_edge(triple["head"], triple["tail"], label=triple["relation"])
    return graph


def retrieve_context(graph, entity, max_depth=3):
    if entity not in graph:
        return ""
    visited = {entity}
    context_set = set()

    def dfs(node, depth):
        if depth > max_depth:
            return
        for neighbor in graph.successors(node):
            data = graph.get_edge_data(node, neighbor)
            rel = data.get("label", "related to")
            context_set.add(f"{node} {rel} {neighbor}")
            if neighbor not in visited:
                visited.add(neighbor)
                dfs(neighbor, depth + 1)
        for neighbor in graph.predecessors(node):
            data = graph.get_edge_data(neighbor, node)
            rel = data.get("label", "related to")
            context_set.add(f"{neighbor} {rel} {node}")
            if neighbor not in visited:
                visited.add(neighbor)
                dfs(neighbor, depth + 1)

    dfs(entity, 1)
    return ". ".join(sorted(context_set))


def answer_question(llm, context, question):
    chain = ANSWER_PROMPT | llm
    return chain.invoke({"context": context, "question": question}).content


def main():
    parser = argparse.ArgumentParser(description="GraphRAG Pipeline")
    parser.add_argument("--file", type=str, help="Path to input text file")
    args = parser.parse_args()

    print("=" * 60)
    print("GraphRAG Pipeline \u2014 Local Knowledge Graph + Multi-Hop QA")
    print("=" * 60)

    print("\n[1/5] Loading LLM (qwen3.5:4b)...")
    llm = setup_llm()
    print("  LLM ready")

    print("\n[2/5] Loading text...")
    text = load_text(args.file)
    preview = text[:100].replace("\n", " ")
    print(f"  Text: {preview}...")

    print("\n[3/5] Extracting triples...")
    triples = extract_triples(llm, text)
    print(f"  Extracted {len(triples)} triples:")
    for t in triples:
        print(f"    ({t['head']}, {t['relation']}, {t['tail']})")

    print("\n[4/5] Building knowledge graph...")
    graph = build_graph(triples)
    print(f"  Nodes ({graph.number_of_nodes()}): {sorted(graph.nodes)}")
    print(f"  Edges ({graph.number_of_edges()}):")
    for source, target, edge_data in graph.edges(data=True):
        print(f"    {source} --[{edge_data.get('label', '?')}]--> {target}")

    print("\n[5/5] Multi-hop QA...")
    question = DEFAULT_QUESTION
    entity = "ChatGPT"
    print(f"  Question: {question}")
    print(f"  Starting entity: {entity}")
    context = retrieve_context(graph, entity, max_depth=3)
    print(f"  Retrieved context: {context}")
    answer = answer_question(llm, context, question)
    print(f"  Answer: {answer}")

    print("\n" + "=" * 60)
    print("Done.")


if __name__ == "__main__":
    main()
