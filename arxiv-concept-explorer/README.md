# arxiv-concept-explorer

A modular Streamlit research assistant backed by a single-tool LangChain agent (`langchain.agents.create_agent` + `search_arxiv_papers`) powered by `ChatGroq` (`openai/gpt-oss-20b`)[cite: 1]. It helps students and researchers compare methodologies, datasets, and baselines across arXiv papers by iteratively refining search queries, narrowing categories, running follow-up searches, enforcing `1K`–`100K` token budgets, streaming live step traces in `st.status(...)`, and persisting history and cached paper metadata in `sqlite3`.

## Key Features

* **Single-Tool Iterative Search Agent (`search_arxiv_papers`):** Uses `create_agent` with `openai/gpt-oss-20b` via Groq and a read-only `arxiv` search tool to refine broad or empty queries, narrow categories (e.g., `cs.CL`, `cs.LG`), and run follow-up searches for cited methods, datasets, and baselines
* **Token Budget Enforcement (`1K`, `5K`, `10K`, `50K`, `100K`):** Tracks cumulative prompt and completion tokens via callbacks/usage metadata (with estimator fallback), dynamically scales `max_tokens`, trims abstracts and conversation history, and halts cleanly before exceeding budget or iteration caps
* **Live Streamlit Step Visibility:** Streams execution updates (`stream_mode="updates"`) into an expandable `st.status(...)` container alongside live token usage and final Markdown comparisons with arXiv IDs and links
* **Local SQLite Persistence (`data/arxiv_explorer.db`):** Stores sessions, run metrics, tool call traces, and cached arXiv paper records across turns and app reloads

## Tech Stack

* **Runtime & Package Manager:** Python 3.13+, `uv`
* **Agent & UI:** `langchain` (`create_agent` + `@tool`), `langchain-groq`, `streamlit`
* **LLM & Data Source:** `openai/gpt-oss-20b` via Groq (free tier); `arxiv` Python package (free arXiv API)
* **Database:** `sqlite3` (`data/arxiv_explorer.db`)

## Project Structure

```text
arxiv-concept-explorer/
├── .env                    # GROQ_API_KEY and environment variables (ignored in git)
├── pyproject.toml            # uv project configuration and dependencies
├── uv.lock                 # Locked dependency versions
├── app.py                  # Streamlit UI entry point, sidebar budget selector, and st.status stream renderer
├── data/                   # Local runtime data directory (gitignored)
│   └── arxiv_explorer.db   # SQLite database for sessions, tool call traces, and cached papers
└── src/                    # Modular application logic
    ├── config.py           # Settings, model ID (openai/gpt-oss-20b), token tiers, and loop limits
    ├── prompts.py          # System prompt for iterative arXiv query refinement and grounded synthesis
    ├── budget/             # Token budget enforcement package
    │   ├── __init__.py     # Public API re-exports
    │   ├── estimator.py    # Fallback char-based token estimator
    │   ├── tracker.py      # BudgetTracker: state, usage accounting, should_stop, next_max_tokens, snapshot
    │   ├── trimming.py     # Budget-aware abstract and history trimming
    │   └── callback.py     # BudgetCallbackHandler: LangChain on_llm_end usage capture
    ├── db/                 # SQLite persistence package
    │   ├── __init__.py     # Public persistence API re-exports
    │   ├── connection.py   # get_connection context manager, init_db schema bootstrap, ID/timestamp helpers
    │   ├── sessions.py     # Session CRUD: create_session, touch_session, list_sessions
    │   ├── runs.py         # Run lifecycle: create_run, finalize_run, get_session_runs
    │   ├── traces.py       # Tool call trace logging: log_tool_trace
    │   └── papers.py       # Cached paper records: upsert_cached_papers, get_cached_papers
    ├── tools.py            # Single @tool definition: search_arxiv_papers using the arxiv package
    └── agent.py            # create_agent wiring, callbacks/stream handling, and clean stop orchestration
```

## Setup & Usage

1. **Install dependencies with `uv`:**
  ```powershell
  uv sync
  ```

2. **Configure environment variables:**
Add your Groq API key to `.env`:
  ```dotenv
  GROQ_API_KEY=your_groq_api_key_here
  ```

3. **Run the Streamlit app:**
```powershell
uv run streamlit run app.py
```

## Scope Boundaries

To keep the MVP focused and free-tier friendly, the project intentionally excludes multiple tools or multi-agent orchestration, full PDF downloading or local vector/RAG indexing, user authentication or cloud/Docker/Terraform deployment configs, and external paid APIs, citation graph scrapers, or reference-manager sync.
