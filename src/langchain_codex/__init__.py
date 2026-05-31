"""langchain-codex — usar créditos do plano ChatGPT/Codex como backend de LLM.

Três camadas:
- ``auth``: empresta/renova o token OAuth do Codex CLI (``CodexAuth``).
- ``client``: clientes ``openai.OpenAI``/``AsyncOpenAI`` apontados ao backend.
- ``chat_models``: ``ChatCodex`` (subclasse de ``ChatOpenAI``) para LangChain.
"""

from .auth import CODEX_BASE_URL, BorrowKeyError, CodexAuth, borrow_codex_key
from .chat_models import (
    DEFAULT_MODEL,
    DEFAULT_REASONING_EFFORT,
    ChatCodex,
    init_codex_chat_model,
)
from .client import (
    codex_async_openai_client,
    codex_openai_client,
    list_codex_models,
)

__all__ = [
    "CODEX_BASE_URL",
    "BorrowKeyError",
    "CodexAuth",
    "borrow_codex_key",
    "codex_openai_client",
    "codex_async_openai_client",
    "list_codex_models",
    "ChatCodex",
    "init_codex_chat_model",
    "DEFAULT_MODEL",
    "DEFAULT_REASONING_EFFORT",
]

__version__ = "0.1.0"
