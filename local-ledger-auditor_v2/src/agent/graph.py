"""Single-tool LangChain agent construction using ChatGroq and query_expense_ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain.agents import create_agent
from langchain_groq import ChatGroq

from src.budgeting.limits import BudgetPolicy, get_budget_policy
from src.config import AppConfig, load_config
from src.data.ledger import DuckDBLedgerManager
from src.tools.expense_ledger import build_query_expense_ledger_tool


class AgentConfigurationError(Exception):
    """Raised when required model credentials or agent components are missing."""


@dataclass(frozen=True)
class AgentBundle:
    """Compiled agent graph together with its active budget policy and single tool."""

    agent: Any
    policy: BudgetPolicy
    model_name: str
    tool_name: str


def build_system_prompt(ledger: DuckDBLedgerManager, policy: BudgetPolicy) -> str:
    """Build a concise system prompt grounding SQL analysis, math, and heuristic flags."""
    schema_block = ledger.schema_prompt_text()
    return (
        "You are a local personal finance analysis agent.\n"
        "You have exactly one tool: `query_expense_ledger`, which executes single, read-only "
        "DuckDB SELECT/WITH queries against the normalized `transactions` ledger.\n\n"
        "Ledger Schema:\n"
        f"{schema_block}\n\n"
        "Investigation & Accuracy Rules:\n"
        "1. Investigate iteratively: start with high-level summaries (such as monthly totals or "
        "category breakdowns) before drilling into specific categories, merchants, or transactions.\n"
        "2. Never perform arithmetic or financial totals in your head from raw rows; always use "
        "deterministic SQL aggregations (SUM, COUNT, AVG, MIN, MAX, GROUP BY) in `query_expense_ledger`.\n"
        "3. Respect sign and flag semantics: check `direction`, `amount`, `currency`, `is_transfer`, "
        "`is_refund`, and `is_duplicate_candidate` rather than assuming all rows are discretionary spend.\n"
        "4. Flagging possible duplicate subscriptions: look for recurring/similar merchants, "
        "matching or recurring amounts, and regular billing intervals, and always label findings as "
        "'candidates for user review' (never confirmed duplicates).\n"
        "5. Ground every number, date range, category, and merchant in tool outputs. Never invent "
        "causal explanations not supported by the ledger data, and state clearly if results are "
        f"incomplete due to data gaps or the active {policy.tier} token budget.\n"
        f"6. Keep responses concise and well within your {policy.max_tokens_per_call}-token per-call limit."
    )


def build_finance_agent(
    ledger: DuckDBLedgerManager,
    *,
    budget_tier: str | None = None,
    config: AppConfig | None = None,
    temperature: float = 0.0,) -> AgentBundle:
    """Create the single-tool LangChain agent backed by Groq `openai/gpt-oss-20b`."""
    app_cfg = config or load_config()
    if not app_cfg.has_groq_api_key:
        raise AgentConfigurationError(
            "GROQ_API_KEY is not configured. Add it to your environment or local .env file."
        )

    active_tier = budget_tier or app_cfg.default_budget_tier
    policy = get_budget_policy(active_tier)

    llm = ChatGroq(
        model=app_cfg.groq_model,
        api_key=app_cfg.groq_api_key,
        temperature=temperature,
        max_tokens=policy.max_tokens_per_call,
        max_retries=1,
    )

    ledger_tool = build_query_expense_ledger_tool(ledger=ledger, policy=policy)
    system_prompt = build_system_prompt(ledger=ledger, policy=policy)

    # create_agent builds the single-tool ReAct graph with `query_expense_ledger` as the sole tool.
    agent_graph = create_agent(
        model=llm,
        tools=[ledger_tool],
        system_prompt=system_prompt,
    )

    return AgentBundle(
        agent=agent_graph,
        policy=policy,
        model_name=app_cfg.groq_model,
        tool_name=ledger_tool.name,
    )