"""Camada 2 — clientes OpenAI apontados para o backend do Codex.

Framework-agnostic: qualquer código que use o SDK ``openai`` pode consumir os
créditos do plano Codex trocando o cliente por um destes. A autenticação é
delegada ao ``CodexAuth`` (token emprestado e renovado por request); a
``api_key`` é só um placeholder exigido pelo construtor do SDK.
"""

from __future__ import annotations

from typing import Any, List

import httpx
import openai

from .auth import CODEX_BASE_URL, CodexAuth, borrow_codex_key

# Placeholder: a credencial real vai no header via CodexAuth, não nesta key.
_PLACEHOLDER_API_KEY = "codex"


def codex_openai_client(**kwargs: Any) -> openai.OpenAI:
    """Retorna um ``openai.OpenAI`` que fala com o backend do Codex."""
    kwargs.setdefault("base_url", CODEX_BASE_URL)
    kwargs.setdefault("api_key", _PLACEHOLDER_API_KEY)
    kwargs.setdefault("http_client", httpx.Client(auth=CodexAuth(), timeout=600.0))
    return openai.OpenAI(**kwargs)


def codex_async_openai_client(**kwargs: Any) -> openai.AsyncOpenAI:
    """Retorna um ``openai.AsyncOpenAI`` que fala com o backend do Codex."""
    kwargs.setdefault("base_url", CODEX_BASE_URL)
    kwargs.setdefault("api_key", _PLACEHOLDER_API_KEY)
    kwargs.setdefault(
        "http_client", httpx.AsyncClient(auth=CodexAuth(), timeout=600.0)
    )
    return openai.AsyncOpenAI(**kwargs)


def list_codex_models() -> List[str]:
    """Lista os slugs de modelo expostos via API pela conta Codex atual."""
    token, account_id = borrow_codex_key()
    headers = {"Authorization": f"Bearer {token}"}
    if account_id:
        headers["ChatGPT-Account-ID"] = account_id

    resp = httpx.get(
        f"{CODEX_BASE_URL}/models",
        params={"client_version": "1.0.0"},
        headers=headers,
        timeout=30.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return [
        m["slug"]
        for m in data.get("models", [])
        if m.get("supported_in_api") and m.get("visibility") == "list"
    ]
