"""
Agent Tools
============
Tools the RAG agent can choose from when answering questions.
Each tool does one specific thing — the agent decides which to use.

Tools:
  - search_earnings_db    : semantic search in ChromaDB
  - search_by_fiscal_year : filtered search by year
  - get_available_documents: lists what's in the database
  - calculate_growth      : computes % change between two numbers
"""

from langchain.tools import tool
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from get_embedding_function import get_embedding_function
import chromadb
import os

CHROMA_PATH = "chroma"


def get_db():
    """Get ChromaDB instance."""
    embedding_function = get_embedding_function()
    return Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embedding_function
    )


@tool
def search_earnings_db(query: str) -> str:
    """
    Search Apple quarterly earnings documents for relevant information.
    Use this for questions about revenue, profit, products, CEO quotes,
    and any financial metrics from Apple earnings reports.
    Returns the top 5 most relevant passages with their source files.
    """
    try:
        db = get_db()
        results = db.similarity_search_with_score(query, k=5)

        if not results:
            return "No relevant documents found for this query."

        output = []
        for i, (doc, score) in enumerate(results, 1):
            source = doc.metadata.get("source", "unknown")
            source = os.path.basename(source)
            output.append(
                f"[{i}] Source: {source} (relevance: {1-score:.2f})\n"
                f"Content: {doc.page_content[:400]}"
            )
        return "\n\n".join(output)
    except Exception as e:
        return f"Search error: {e}"


@tool
def search_by_fiscal_year(query: str, fiscal_year: str) -> str:
    """
    Search Apple earnings documents filtered to a specific fiscal year.
    Use this when the question is about a specific year (e.g. FY2024, FY2023).
    fiscal_year should be in format: fy2024, fy2023, fy2022, fy2021, fy2020.
    Returns relevant passages only from that fiscal year.
    """
    try:
        db = get_db()
        # Get all results then filter by source filename
        results = db.similarity_search_with_score(query, k=20)

        filtered = [
            (doc, score) for doc, score in results
            if fiscal_year.lower() in doc.metadata.get("source", "").lower()
        ]

        if not filtered:
            return f"No documents found for fiscal year {fiscal_year}. Available years: fy2020-fy2026."

        output = []
        for i, (doc, score) in enumerate(filtered[:5], 1):
            source = os.path.basename(doc.metadata.get("source", "unknown"))
            output.append(
                f"[{i}] Source: {source}\n"
                f"Content: {doc.page_content[:400]}"
            )
        return "\n\n".join(output)
    except Exception as e:
        return f"Search error: {e}"


@tool
def get_available_documents() -> str:
    """
    List all Apple earnings documents available in the database.
    Use this when you need to know what data is available before searching,
    or when asked what quarters/years are covered.
    Returns a list of all indexed PDF files.
    """
    try:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        collections = client.list_collections()
        if not collections:
            return "No collections found in database."

        collection = client.get_collection(collections[0].name)
        results = collection.get(include=["metadatas"])

        sources = set()
        for meta in results["metadatas"]:
            source = meta.get("source", "")
            if source:
                sources.add(os.path.basename(source))

        if not sources:
            return "No documents found."

        sorted_sources = sorted(sources)
        return (
            f"Available documents ({len(sorted_sources)} files):\n" +
            "\n".join(f"  - {s}" for s in sorted_sources)
        )
    except Exception as e:
        return f"Error listing documents: {e}"


@tool
def calculate_growth(start_value: float, end_value: float) -> str:
    """
    Calculate percentage growth between two values.
    Use this when asked about growth rates, year-over-year changes,
    or percentage differences between two financial figures.
    start_value: the earlier/baseline value
    end_value: the later/current value
    Returns the percentage change with direction (growth or decline).
    """
    try:
        if start_value == 0:
            return "Cannot calculate growth from zero base value."
        change = ((end_value - start_value) / start_value) * 100
        direction = "growth" if change > 0 else "decline"
        return (
            f"From {start_value:,.2f} to {end_value:,.2f}: "
            f"{abs(change):.1f}% {direction}"
        )
    except Exception as e:
        return f"Calculation error: {e}"


# List of all tools for the agent
ALL_TOOLS = [
    search_earnings_db,
    search_by_fiscal_year,
    get_available_documents,
    calculate_growth,
]