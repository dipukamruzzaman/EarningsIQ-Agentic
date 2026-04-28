"""
Agentic RAG — Prompt-based Tool Calling
=========================================
Uses explicit JSON tool selection prompting instead of
native tool binding — works reliably with Mistral 7B locally.
"""

import argparse
import json
import re
from langchain_ollama import OllamaLLM
from tools import ALL_TOOLS, search_earnings_db, search_by_fiscal_year, get_available_documents, calculate_growth

TOOL_MAP = {tool.name: tool for tool in ALL_TOOLS}

TOOL_DESCRIPTIONS = """
Available tools:
1. search_earnings_db(query) - Search all Apple earnings documents
2. search_by_fiscal_year(query, fiscal_year) - Search filtered by year e.g. fy2024
3. get_available_documents() - List all indexed PDF files
4. calculate_growth(start_value, end_value) - Calculate % change between two numbers
"""

SELECTOR_PROMPT = """You are a financial analyst assistant for Apple earnings data (FY2020-FY2026).

{tools}

Given this question, respond with ONLY a JSON object selecting the best tool:
Question: {question}

Rules:
- For listing available documents: use get_available_documents
- For revenue/financial questions: use search_earnings_db
- For questions about specific years: use search_by_fiscal_year
- For growth/percentage calculations: use calculate_growth

Respond with ONLY valid JSON, no other text:
{{"tool": "tool_name", "args": {{"arg1": "value1"}}}}

For get_available_documents use: {{"tool": "get_available_documents", "args": {{}}}}
For search_earnings_db use: {{"tool": "search_earnings_db", "args": {{"query": "your search query"}}}}
For search_by_fiscal_year use: {{"tool": "search_by_fiscal_year", "args": {{"query": "search query", "fiscal_year": "fy2024"}}}}
For calculate_growth use: {{"tool": "calculate_growth", "args": {{"start_value": 0.0, "end_value": 0.0}}}}"""

ANSWER_PROMPT = """You are a financial analyst assistant for Apple earnings data.

Question: {question}

Information retrieved from Apple earnings documents:
{tool_result}

Based ONLY on the information above, give a clear direct answer.
Include the specific figures and cite the source PDF file.
If the information is insufficient, say what you found and what's missing."""


def extract_json(text: str) -> dict:
    """Extract JSON from LLM response."""
    text = text.strip()
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except:
            pass
    return {}


def run_agent(question: str, verbose: bool = True) -> dict:
    llm = OllamaLLM(model="mistral", temperature=0)
    steps = []
    tools_used = []

    if verbose:
        print(f"\n{'='*60}")
        print(f"  AGENTIC RAG")
        print(f"  Question: {question}")
        print(f"{'='*60}\n")

    # ── Step 1: Select tool ──────────────────────────────────
    selector_input = SELECTOR_PROMPT.format(
        tools=TOOL_DESCRIPTIONS,
        question=question
    )

    if verbose:
        print("🧠 Thinking — which tool to use?")

    tool_selection_raw = llm.invoke(selector_input)

    if verbose:
        print(f"   Raw selection: {tool_selection_raw[:200]}")

    tool_selection = extract_json(tool_selection_raw)

    if not tool_selection or "tool" not in tool_selection:
        # Fallback — default to search
        tool_selection = {
            "tool": "search_earnings_db",
            "args": {"query": question}
        }
        if verbose:
            print("   ⚠️ Could not parse tool selection, defaulting to search")

    tool_name = tool_selection.get("tool", "search_earnings_db")
    tool_args = tool_selection.get("args", {})

    if verbose:
        print(f"\n🔧 Tool selected: {tool_name}")
        print(f"   Args: {tool_args}\n")

    steps.append({"type": "tool_call", "tool": tool_name, "args": tool_args})
    tools_used.append(tool_name)

    # ── Step 2: Execute tool ─────────────────────────────────
    if tool_name in TOOL_MAP:
        try:
            tool_result = TOOL_MAP[tool_name].invoke(tool_args)
        except Exception as e:
            tool_result = f"Tool error: {e}"
    else:
        tool_result = f"Unknown tool: {tool_name}"
        tool_name = "search_earnings_db"
        tool_result = TOOL_MAP[tool_name].invoke({"query": question})

    if verbose:
        print(f"📄 Tool result:\n{str(tool_result)[:500]}\n")

    steps.append({"type": "tool_result", "content": str(tool_result)[:500]})

    # ── Step 3: Generate answer ──────────────────────────────
    if verbose:
        print("💭 Generating answer from retrieved information...")

    answer_input = ANSWER_PROMPT.format(
        question=question,
        tool_result=tool_result
    )

    answer = llm.invoke(answer_input)

    if verbose:
        print(f"\n✅ Answer:\n{answer}\n")

    steps.append({"type": "answer", "content": answer})

    if verbose:
        print(f"{'='*60}")
        print(f"  Tools used : {tools_used}")
        print(f"  Steps taken: {len(steps)}")
        print(f"{'='*60}\n")

    return {
        "question":    question,
        "answer":      answer,
        "steps":       steps,
        "tools_used":  tools_used,
        "total_steps": len(steps),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", type=str)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    result = run_agent(args.question, verbose=not args.quiet)
    if args.quiet:
        print(f"\nAnswer: {result['answer']}")
        print(f"Tools : {result['tools_used']}")


if __name__ == "__main__":
    main()