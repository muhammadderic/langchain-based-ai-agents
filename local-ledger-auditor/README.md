# Personal Finance Analysis Agent

A local, single-tool LangChain agent that investigates your own bank
transaction exports — answering questions like *"Where did my spending
spike last month?"* or *"Do I have duplicate subscriptions?"* — without
sending your financial data to a hosted SaaS service.

Your transaction data stays on your machine, in a local in-memory DuckDB
database. Only your questions, bounded SQL query results, and the model's
reasoning are sent to the Groq-hosted LLM.

## How It Works

1. You upload a bank CSV export, or point the app at a SQLite ledger.
2. The app normalizes it into a consistent transaction schema and loads it
   into a local, read-only DuckDB database for the current session.
3. You ask a natural-language question in the chat box.
4. A LangChain agent (Groq's `openai/gpt-oss-20b`) investigates iteratively
   using a single tool, `query_expense_ledger`, running read-only SQL
   queries against your data — checking monthly totals, drilling into
   categories and merchants, and flagging recurring/duplicate charges as
   candidates for your review.
5. You get a concise answer grounded in the actual query results, plus live
   visibility into every step the agent took and how many tokens it used
   against your selected session budget.

## Architecture

- **Ingestion** (`src/data/ingestion.py`) — loads CSV (pandas) or SQLite
  (`sqlite3`) files, validating type, size, and basic integrity.
- **Normalization** (`src/data/normalization.py`) — maps varied bank
  column formats onto a canonical transaction schema (date, description,
  merchant, amount, currency, direction, category). Invalid rows are
  flagged, never silently dropped.
- **Ledger** (`src/data/ledger.py`) — a private, in-memory DuckDB
  connection holding your normalized transactions, with execution
  safeguards (read-only enforcement, bounded rows, query timeout).
- **Tool** (`src/tools/expense_ledger.py`) — the application's one and
  only project-specific tool, `query_expense_ledger`, wrapping the ledger
  for the agent to call.
- **Agent** (`src/agent/graph.py`, `src/agent/runner.py`) — constructs the
  LangChain agent (`langchain.agents.create_agent`) and drives its
  execution one step at a time, so the token budget can be checked and
  enforced before every single model call.
- **Budgeting** (`src/budgeting/tracker.py`, `src/budgeting/limits.py`) —
  tracks actual cumulative token usage reported by Groq and enforces the
  selected cap by scaling `max_tokens` and truncating input/history/tool
  results as the budget depletes.
- **UI** (`src/ui/streamlit_app.py`) — the Streamlit chat interface: file
  upload, budget selector, live agent-step display, and session reset.

## Folder Structure

```text
project-root/
├── .env                      # Your local API key (never committed)
├── .env.example               # Required environment-variable names
├── .gitignore
├── pyproject.toml
├── uv.lock
├── README.md
├── main.py                   # Streamlit entry point
└── src/
    ├── __init__.py
    ├── config.py
    ├── ui/
    │   └── streamlit_app.py
    ├── agent/
    │   ├── graph.py
    │   └── runner.py
    ├── tools/
    │   └── expense_ledger.py
    ├── data/
    │   ├── ingestion.py
    │   ├── normalization.py
    │   └── ledger.py
    └── budgeting/
        ├── tracker.py
        └── limits.py
```

## Prerequisites

- Python 3.13+
- [`uv`](https://docs.astral.sh/uv/) for environment and dependency
  management
- A [Groq API key](https://console.groq.com/) (free tier is supported)

## Setup

1. **Clone/open the project and install dependencies:**

   ```powershell
   uv sync
   ```

2. **Configure your API key:**

   ```powershell
   copy .env.example .env
   ```

   Then edit `.env` and set:

   ```bash
   GROQ_API_KEY=your_groq_api_key_here
   ```

3. **Run the app:**

   ```powershell
   uv run streamlit run main.py
   ```

   This opens the app in your browser, typically at `http://localhost:8501`.

## Usage

1. **Upload your data** in the sidebar — a bank CSV export, or a SQLite
   ledger. If a SQLite file has multiple tables, you'll be prompted to
   specify which one to import.
2. **Select a token budget** for the session from the sidebar:

   | Tier | Cumulative budget | Max tokens per model call |
   |------|-------------------|----------------------------|
   | 1K   | 1,000 tokens      | 256                        |
   | 5K   | 5,000 tokens      | 512                        |
   | 10K  | 10,000 tokens     | 768                        |
   | 50K  | 50,000 tokens     | 1,024                      |
   | 100K | 100,000 tokens    | 1,536                      |

   Changing the tier starts a new cumulative count for the session.
3. **Ask a question** in the chat box, e.g.:
   - "Where did my spending spike last month?"
   - "What are my top 5 merchants by total spend?"
   - "Do I have any duplicate or recurring subscriptions?"
4. **Watch the live investigation** inside the status panel — each SQL
   query the agent runs, the result it got back, and the running token
   count.
5. **Reset the session** any time from the sidebar to clear your data,
   conversation, and token usage and start fresh.

## Supported Input Formats

- **CSV** — any bank export with recognizable column names for date,
  description, and amount (or separate debit/credit columns). Common
  header variants (e.g. `Transaction Date`, `Debit`/`Credit`,
  `Merchant`/`Payee`) are automatically mapped.
- **SQLite** (`.sqlite`, `.db`) — read via Python's standard-library
  `sqlite3`. If the file has exactly one user table, it's selected
  automatically; otherwise you'll be asked to specify which table to
  import.

During normalization:
- Dates are parsed from mixed formats; unparsable dates are flagged, not
  discarded.
- Amounts are parsed from signed values, parenthesis-negative notation
  (`(45.00)`), or merged debit/credit columns, into one signed `amount`
  column (negative = outflow).
- Transaction direction (debit/credit) is derived from the amount's sign.
- Rows that fail validation are kept and labeled `is_valid = false` with a
  reason, rather than silently dropped — you'll see a count and summary of
  these in the sidebar after upload.

## Token Budget Behavior

The selected tier is enforced in two ways simultaneously:
- **Per-call scaling** — the `max_tokens` requested from the model shrinks
  as the remaining budget shrinks.
- **Cumulative enforcement** — actual prompt + completion tokens reported
  by Groq after every model call are tallied; before each further step, the
  agent checks whether the remaining budget can *safely* cover another
  call. If not, the investigation stops cleanly and reports what was found
  so far, rather than being cut off mid-answer or silently exceeding the
  cap.

Input (conversation history and tool results) is also truncated as needed
to fit within the remaining budget for each call, always preserving the
system instructions and preferring the most recent context.

## Privacy & Data Handling

- Your uploaded file is read only long enough to parse it; it is never
  written to persistent storage by the app.
- Normalized transaction data lives only in an in-memory DuckDB database
  for the current browser session, and is cleared on reset or when the
  Streamlit process ends.
- The LLM provider (Groq) receives only: your natural-language questions,
  the agent's own reasoning/tool-call text, and bounded, aggregated SQL
  query results — never your raw uploaded file.
- No data is sent to any cloud storage, database, or analytics service.

## Known Limitations

This is a single-session, local-first MVP. It does **not** include:
- Bank account connections, open-banking integrations, or automatic sync.
- Cloud storage, a hosted database, or cloud deployment.
- Payment processing, budgeting automation, or investment/tax/credit
  advice.
- Multiple tools, multi-agent orchestration, or write-capable SQL.
- A vector database, embeddings, or document/PDF ingestion.
- User accounts, authentication, or cross-session memory — each session
  starts fresh after a reset or app restart.
- Confirmed duplicate-subscription detection — recurring/duplicate charges
  are surfaced as **candidates for your review**, never as confirmed
  facts.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `RuntimeError: GROQ_API_KEY is not set` on startup | `.env` is missing or doesn't contain a valid key — see Setup step 2. |
| "SQLite file has multiple tables…" | Expected for multi-table ledgers — enter the specific table name when prompted. |
| "Budget exhausted for this session" | The selected tier's cumulative cap was reached — select a larger tier or reset the session. |
| A query is rejected by the agent silently retries | The agent attempted something outside the read-only SQL contract (write, multi-statement, disallowed function) and is correctly being blocked — this is expected safety behavior, not a bug. |
| Upload fails with a file-type or size error | Only `.csv`, `.sqlite`, and `.db` files are supported, up to the configured size limit (`MAX_UPLOAD_FILE_SIZE_MB` in `config.py`). |

## Tech Stack

Python 3.13+ · `uv` · `langchain` · `langchain-groq` (Groq `openai/gpt-oss-20b`) · `streamlit` · `pandas` · `duckdb`