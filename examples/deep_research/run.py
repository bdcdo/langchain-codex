"""Demo: deep research do deepagents usando créditos do plano Codex.

Adaptação do exemplo oficial
https://github.com/langchain-ai/deepagents/tree/main/examples/deep_research —
a única diferença essencial é o modelo: em vez de Claude/Gemini, usamos
``ChatCodex`` (plano ChatGPT/Codex).

Uso:
    uv run python examples/deep_research/run.py "sua pergunta de pesquisa"
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from deepagents import create_deep_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage

from langchain_codex import ChatCodex
from research_agent.prompts import (
    RESEARCHER_INSTRUCTIONS,
    RESEARCH_WORKFLOW_INSTRUCTIONS,
    SUBAGENT_DELEGATION_INSTRUCTIONS,
)
from research_agent.tools import tavily_search, think_tool

# Carrega TAVILY_API_KEY de examples/deep_research/.env
load_dotenv(Path(__file__).parent / ".env")

# Limites (iguais ao exemplo upstream)
max_concurrent_research_units = 3
max_researcher_iterations = 3

current_date = datetime.now().strftime("%Y-%m-%d")

INSTRUCTIONS = (
    RESEARCH_WORKFLOW_INSTRUCTIONS
    + "\n\n"
    + "=" * 80
    + "\n\n"
    + SUBAGENT_DELEGATION_INSTRUCTIONS.format(
        max_concurrent_research_units=max_concurrent_research_units,
        max_researcher_iterations=max_researcher_iterations,
    )
)

research_sub_agent = {
    "name": "research-agent",
    "description": (
        "Delegate research to the sub-agent researcher. Only give this "
        "researcher one topic at a time."
    ),
    "system_prompt": RESEARCHER_INSTRUCTIONS.format(date=current_date),
    "tools": [tavily_search, think_tool],
}

# >>> A troca que importa: o cérebro do agente é o plano Codex. <<<
# REASONING_EFFORT pode baixar o nível (default xhigh) para runs mais rápidos.
model = ChatCodex(
    model="gpt-5.5",
    reasoning_effort=os.environ.get("REASONING_EFFORT", "xhigh"),
)


class SearchLogger(BaseCallbackHandler):
    """Registra cada chamada de tavily_search (query) durante o run."""

    def __init__(self) -> None:
        self.searches: list[str] = []

    def on_tool_start(self, serialized, input_str, **kwargs) -> None:
        name = (serialized or {}).get("name") or kwargs.get("name") or ""
        if name == "tavily_search":
            query = input_str
            inputs = kwargs.get("inputs")
            if isinstance(inputs, dict) and inputs.get("query"):
                query = inputs["query"]
            self.searches.append(str(query))
            print(f"  [busca {len(self.searches)}] {query}", flush=True)

agent = create_deep_agent(
    model=model,
    tools=[tavily_search, think_tool],
    system_prompt=INSTRUCTIONS,
    subagents=[research_sub_agent],
)


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        question = (
            "What are the latest developments in small language models in 2025?"
        )
    print(f"\n>>> Pergunta: {question}\n", flush=True)
    print(">>> Buscas Tavily (ao vivo):", flush=True)

    logger = SearchLogger()
    result = agent.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={"callbacks": [logger], "recursion_limit": 100},
    )

    # Salva um trace das mensagens (inclui tool calls e resultados das buscas).
    trace_path = Path(__file__).parent / "last_run_trace.json"
    trace = []
    for msg in result["messages"]:
        trace.append(
            {
                "type": msg.__class__.__name__,
                "text": (getattr(msg, "text", None) or "")[:500],
                "tool_calls": [tc.get("name") for tc in getattr(msg, "tool_calls", [])],
            }
        )
    trace_path.write_text(json.dumps(trace, ensure_ascii=False, indent=2))

    print(
        f"\n>>> {len(logger.searches)} busca(s) Tavily executada(s). "
        f"Trace completo em {trace_path.name}",
        flush=True,
    )

    final = result["messages"][-1]
    text = getattr(final, "text", None)
    print("\n" + "=" * 80 + "\nRELATÓRIO FINAL\n" + "=" * 80 + "\n")
    print(text if text else final.content)


if __name__ == "__main__":
    main()
