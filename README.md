# 🤖 EarningsIQ-Agentic — Agentic RAG with LangGraph + Tool Use

> A reasoning AI agent that decides *how* to answer Apple earnings questions — choosing from 4 specialised tools, executing them, and generating grounded answers. Built with LangGraph, Mistral 7B, ChromaDB, and Ollama. 100% local. Zero cost.

![Python](https://img.shields.io/badge/Python-3.11.9-blue?style=flat-square&logo=python)
![LangGraph](https://img.shields.io/badge/LangGraph-1.1.9-green?style=flat-square)
![Mistral](https://img.shields.io/badge/LLM-Mistral%207B-orange?style=flat-square)
![Tools](https://img.shields.io/badge/Tools-4%20agent%20tools-amber?style=flat-square)
![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5.8-purple?style=flat-square)
![Cost](https://img.shields.io/badge/Cost-%240.00-brightgreen?style=flat-square)
![Privacy](https://img.shields.io/badge/Privacy-100%25%20Local-brightgreen?style=flat-square)

> **Part of the EarningsIQ learning series:**
> - [EarningsIQ](https://github.com/dipukamruzzaman/EarningsIQ) — Basic RAG
> - [EarningsIQ-Advanced](https://github.com/dipukamruzzaman/EarningsIQ-Advanced) — Query rewriting + re-ranking
> - [RAG-Eval](https://github.com/dipukamruzzaman/RAG-Eval) — Ragas evaluation framework
> - **EarningsIQ-Agentic** — Agentic RAG with tool use ← you are here

---

## 🎯 What Makes This Different

Every previous project used a **fixed pipeline** — embed → retrieve → generate, the same steps every time regardless of what was asked.

This project uses an **agent** — Mistral 7B reasons about what to do, picks the right tool, executes it, and generates an answer. Different questions trigger different tools.

| Question type | Pipeline RAG | Agentic RAG |
|--------------|-------------|-------------|
| "What was Q4 FY2024 revenue?" | Searches all docs | Filters to FY2024 specifically |
| "What docs are available?" | Can't answer | Calls `get_available_documents` |
| "Calculate 31% growth" | Can't calculate | Calls `calculate_growth` directly |
| "Services trend 2020-2025" | One search, incomplete | Plans multi-step retrieval |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    User question                         │
└─────────────────────────┬───────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│                  Agent core (agent.py)                   │
│                                                          │
│   Mistral 7B reads question → outputs JSON tool choice   │
│   {"tool": "...", "args": {...}}                         │
│                                                          │
│   Executes selected tool → gets result                   │
│   Generates grounded answer from result                  │
└──────────┬──────────────────────────────────────────────┘
           │ picks one of
           ▼
┌──────────────────────────────────────────────────────────┐
│                    Tools (tools.py)                       │
│                                                          │
│  search_earnings_db      → ChromaDB semantic search      │
│  search_by_fiscal_year   → ChromaDB filtered by year     │
│  get_available_documents → lists all indexed PDFs        │
│  calculate_growth        → computes % change             │
└──────────┬───────────────────────────────────────────────┘
           │ search tools query
           ▼
┌─────────────────────────────────────────────────────────┐
│              ChromaDB (370 vectors)                      │
│         Apple earnings FY2020–FY2026                     │
│              18 PDF files indexed                        │
└─────────────────────────────────────────────────────────┘
```

---

## 🛠️ The Four Tools

### `search_earnings_db`
General semantic search across all 18 Apple earnings PDFs. Uses ChromaDB cosine similarity to retrieve top 5 most relevant chunks. Best for broad revenue, product, and CEO quote questions.

### `search_by_fiscal_year`
Filtered search — retrieves 20 results then narrows to chunks from a specific fiscal year (e.g. `fy2024`, `fy2023`). More precise when the question clearly targets one year. The agent automatically detects fiscal year mentions and selects this tool.

### `get_available_documents`
No database query — simply lists all 18 indexed PDF filenames from ChromaDB. Used when asked "what data do you have?" or "which quarters are covered?" Returns instantly without calling the LLM.

### `calculate_growth`
Pure arithmetic — no database involved. Takes `start_value` and `end_value`, returns percentage change with direction (growth or decline). Used for questions like "how much did revenue grow from X to Y?" — the agent retrieves the figures then calls this tool to compute.

---

## 🧠 How Tool Selection Works

Instead of native LangChain tool binding (which struggles with smaller local models), this project uses **prompt-based JSON tool selection** — a pattern that works reliably with Mistral 7B:

```
SELECTOR PROMPT:
Given this question: {question}
Available tools: search_earnings_db, search_by_fiscal_year,
                 get_available_documents, calculate_growth

Respond with ONLY valid JSON selecting the best tool:
{"tool": "tool_name", "args": {"arg1": "value1"}}
```

Mistral returns structured JSON. The agent parses it, executes the tool, then generates the final answer from the tool result. Clean separation of reasoning, tool use, and generation.

---

## 📊 Test Results

| Question | Tool Selected | Answer | Notes |
|----------|--------------|--------|-------|
| "Apple revenue Q4 FY2024?" | `search_by_fiscal_year` | $94.9 billion ✅ | Correctly filtered to FY2024 |
| "Gross margin FY2022?" | `search_by_fiscal_year` | "Not found" ✅ | Honest — chunk had cash flow not margin |
| "Growth from 94.9B to 124.3B?" | `calculate_growth` | 31.0% growth ✅ | Skipped database — pure calculation |
| "Services trend FY2020-2025?" | `search_earnings_db` | Partial ⚠️ | Single tool call limitation |

### QA Findings

**Finding 1 — Intelligent tool routing works** ✅
The agent correctly identified `search_by_fiscal_year` for year-specific questions and `calculate_growth` for arithmetic — demonstrating genuine reasoning over a fixed pipeline.

**Finding 2 — Faithful "not found" behaviour** ✅
When retrieved chunks didn't contain gross margin data, the agent said so rather than hallucinating. This is the correct behaviour for a financial assistant.

**Finding 3 — Hallucinated source citation after calculation** ⚠️
After correctly computing 31.0% growth, Mistral fabricated a "Form 10-Q" source reference. The calculation was correct but the citation was invented. Fix: add a post-processing step that strips source citations from `calculate_growth` results since no document was consulted.

**Finding 4 — Single tool call limits multi-year synthesis** ⚠️
The "Services trend FY2020-2025" question requires searching two years then calculating growth. Current implementation makes one tool call per question. Fix: implement a proper multi-step loop using LangGraph state graph with conditional edges.

**Finding 5 — Prompt-based tool selection more reliable than native binding** ✅
Native `bind_tools()` on `ChatOllama` with Mistral 7B produced descriptions of tools rather than actual calls. Explicit JSON prompt engineering solved this — a useful pattern for local model tool use.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.11.x
- Ollama installed with `mistral` and `nomic-embed-text` pulled
- ChromaDB populated with Apple earnings data (copy from EarningsIQ)

### 1. Clone

```bash
git clone https://github.com/dipukamruzzaman/EarningsIQ-Agentic.git
cd EarningsIQ-Agentic
```

### 2. Set Up Environment

```bash
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Copy ChromaDB from EarningsIQ

```bash
xcopy ..\EarningsIQ\chroma chroma\ /s /e /i
```

### 4. Run the Agent

```bash
python agent.py "What was Apple revenue in Q4 FY2024?"
python agent.py "What documents are available in the database?"
python agent.py "Calculate the growth from 94.9 billion to 124.3 billion"
python agent.py "What was Apple gross margin in FY2022?"
```

---

## 📁 Project Structure

```
EarningsIQ-Agentic/
├── agent.py                    # ⭐ Main agent — reasoning + tool execution
├── tools.py                    # 4 agent tools
├── get_embedding_function.py   # Embedding model config
├── query_data.py               # Basic RAG (reference)
├── reranker.py                 # Cross-encoder (available for tools)
├── chroma/                     # ChromaDB vector database
├── data/                       # Apple earnings PDFs
├── requirements.txt
└── README.md
```

---

## 💡 Key Learnings

**Native tool binding struggles with small local models.** `ChatOllama.bind_tools()` with Mistral 7B produced tool descriptions instead of tool calls. Prompt-based JSON selection — explicitly asking the model to output `{"tool": "...", "args": {...}}` — is more reliable for 7B models.

**Tool routing is genuine intelligence.** The agent correctly chose `search_by_fiscal_year` vs `search_earnings_db` vs `calculate_growth` based on question semantics — not keyword matching. This demonstrates real reasoning.

**Honesty is a feature.** When retrieved chunks didn't contain the answer, the agent said so rather than hallucinating. For financial data this is critical — a wrong number is worse than no number.

**Single tool call is the current ceiling.** Multi-step tool chaining (search FY2020 → search FY2025 → calculate growth) requires a proper LangGraph state loop with conditional edges. This is the natural next upgrade.

**Agentic systems need more QA, not less.** Every new capability (tool selection, calculation) introduced new failure modes (hallucinated citations, single-call limits). The QA mindset becomes more important, not less, as systems get more capable.

---

## 🔮 Future Improvements

- [ ] Multi-step loop — search multiple years then calculate in one run
- [ ] Proper LangGraph state graph with conditional edges
- [ ] Post-processing to strip hallucinated citations from calculation results
- [ ] Streamlit web app showing agent thought process live
- [ ] Add web search tool for post-cutoff Apple news
- [ ] Memory across conversation turns
- [ ] Self-critique node — agent checks its own answer before returning

---

## 🐛 Troubleshooting

| Error | Fix |
|-------|-----|
| `bind_tools AttributeError` | Use `OllamaLLM` not `ChatOllama` for prompt-based approach |
| `create_react_agent` deprecated | Import from `langgraph.prebuilt` not `langchain.agents` |
| Agent describes tool instead of using it | Switch to prompt-based JSON selection pattern |
| JSON parse failure | Agent falls back to `search_earnings_db` automatically |

---

## 📬 Contact

**Md Kamruzzaman** — QA Engineer & AI Automation Specialist

- 📧 [dipukamruzzaman1@gmail.com](mailto:dipukamruzzaman1@gmail.com)
- 💼 [linkedin.com/in/md-kamruzzaman-sqa](https://www.linkedin.com/in/md-kamruzzaman-sqa)
- 🐙 [github.com/dipukamruzzaman](https://github.com/dipukamruzzaman)
- 🌐 [mk-qa-engineer.netlify.app](https://mk-qa-engineer.netlify.app/)

---

## 📄 License

MIT — free to use, modify, and share.

---

*Fourth project in a 4-month AI Automation Engineer learning journey. Each project builds on the previous: Basic RAG → Advanced RAG → Evaluation → Agentic RAG. The progression from fixed pipelines to reasoning agents mirrors the real evolution of production AI systems.*

*Total cost: $0.00. Total privacy compromised: 0%.*
