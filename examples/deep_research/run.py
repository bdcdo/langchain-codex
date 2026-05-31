"""Demo: deep research do deepagents usando créditos do plano Codex.

Adaptação do exemplo oficial
https://github.com/langchain-ai/deepagents/tree/main/examples/deep_research —
a única diferença essencial é o modelo: em vez de Claude/Gemini, usamos
``ChatCodex`` (plano ChatGPT/Codex).

Uso:
    uv run python examples/deep_research/run.py "sua pergunta de pesquisa"
"""

import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from deepagents import create_deep_agent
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
model = ChatCodex(model="gpt-5.5")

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

    result = agent.invoke({"messages": [HumanMessage(content=question)]})

    final = result["messages"][-1]
    text = getattr(final, "text", None)
    print("\n" + "=" * 80 + "\nRELATÓRIO FINAL\n" + "=" * 80 + "\n")
    print(text if text else final.content)


if __name__ == "__main__":
    main()
