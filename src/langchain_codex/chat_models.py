"""Camada 3 — chat model LangChain apontado para o backend do Codex.

``ChatCodex`` é uma subclasse de ``ChatOpenAI`` que injeta os defaults do Codex
(base_url, Responses API, ``store=False``, ``CodexAuth`` nos clientes HTTP e
``reasoning_effort``). Herdar de ``ChatOpenAI`` é o padrão para provedores
OpenAI-compatíveis e mantém compatibilidade total com LangChain/LangGraph/LCEL,
deepagents e ``init_chat_model``.
"""

from __future__ import annotations

from typing import Any, Optional

import httpx
from langchain_core.language_models import LanguageModelInput
from langchain_openai import ChatOpenAI

from .auth import CODEX_BASE_URL, CodexAuth

DEFAULT_MODEL = "gpt-5.5"
# Nível de reasoning default. O backend do Codex aceita, do menor para o maior:
# "minimal", "low", "medium", "high", "xhigh". Default no máximo ("xhigh").
DEFAULT_REASONING_EFFORT = "xhigh"
# Placeholder: a credencial real vai no header via CodexAuth.
_PLACEHOLDER_API_KEY = "codex"
# O backend do Codex exige `instructions` não-vazio (400 'Instructions are
# required'); usado quando a conversa não traz nenhuma system message.
_DEFAULT_INSTRUCTIONS = "You are a helpful assistant."


def _extract_text(content: Any) -> str:
    """Extrai texto plano de um content (str ou lista de blocos)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(content)


def _repair_event(event: Any, items: list) -> Any:
    """Conserta os eventos de streaming do backend do Codex.

    O backend emite ``response.completed`` com ``response.output = None`` (o
    conteúdo só vem nos deltas / ``response.output_item.done``). O parser do
    ``langchain-openai`` itera ``response.output`` no evento final e quebra.
    Aqui acumulamos os itens de ``output_item.done`` e reinjetamos em
    ``response.output`` quando o evento final vier vazio.
    """
    etype = getattr(event, "type", None)
    if etype == "response.output_item.done":
        item = getattr(event, "item", None)
        if item is not None:
            items.append(item)
    elif etype in ("response.completed", "response.incomplete"):
        resp = getattr(event, "response", None)
        if resp is not None and getattr(resp, "output", None) is None:
            try:
                resp.output = list(items)
            except Exception:
                object.__setattr__(resp, "output", list(items))
    return event


class _RepairSyncStream:
    """Proxy de Stream síncrono que aplica ``_repair_event`` em cada evento."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._items: list = []
        self._entered: Any = inner

    def __enter__(self) -> "_RepairSyncStream":
        if hasattr(self._inner, "__enter__"):
            self._entered = self._inner.__enter__()
        return self

    def __exit__(self, *exc: Any) -> Any:
        if hasattr(self._inner, "__exit__"):
            return self._inner.__exit__(*exc)
        return None

    def __iter__(self):
        for event in self._entered:
            yield _repair_event(event, self._items)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _RepairAsyncStream:
    """Proxy de Stream assíncrono que aplica ``_repair_event`` em cada evento."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._items: list = []
        self._entered: Any = inner

    async def __aenter__(self) -> "_RepairAsyncStream":
        if hasattr(self._inner, "__aenter__"):
            self._entered = await self._inner.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> Any:
        if hasattr(self._inner, "__aexit__"):
            return await self._inner.__aexit__(*exc)
        return None

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        async for event in self._entered:
            yield _repair_event(event, self._items)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _wrap_sync_create(original):
    def create(*args: Any, **kwargs: Any):
        result = original(*args, **kwargs)
        if kwargs.get("stream"):
            return _RepairSyncStream(result)
        return result

    return create


def _wrap_async_create(original):
    async def create(*args: Any, **kwargs: Any):
        result = await original(*args, **kwargs)
        if kwargs.get("stream"):
            return _RepairAsyncStream(result)
        return result

    return create


def _finalize_response(items: list, final_response: Any) -> Any:
    """Garante que o ``Response`` final tenha ``output`` com todos os itens.

    Os itens de ``output_item.done`` carregam o reasoning com
    ``encrypted_content``; injetá-los no ``response.output`` permite ao
    ``langchain-openai`` reconstruir a mensagem com o reasoning preservado.
    """
    if final_response is not None and getattr(final_response, "output", None) is None:
        try:
            final_response.output = list(items)
        except Exception:
            object.__setattr__(final_response, "output", list(items))
    return final_response


class _RawShim:
    """Imita o objeto de ``with_raw_response.create`` (``.parse()`` + headers)."""

    def __init__(self, response: Any) -> None:
        self._response = response
        self.headers: dict = {}

    def parse(self) -> Any:
        return self._response


def _wrap_sync_raw_create(responses_resource: Any):
    """Caminho não-streaming: força stream, agrega e devolve um Response inteiro.

    O backend do Codex exige ``stream=True``, mas o ``_generate`` não-streaming
    do langchain monta a mensagem a partir do ``response.output`` completo (que
    inclui o reasoning criptografado). Forçamos o stream no HTTP, agregamos os
    eventos e devolvemos um Response como se fosse uma resposta não-streaming.
    """

    def create(*args: Any, **kwargs: Any) -> _RawShim:
        kwargs["stream"] = True
        stream = responses_resource.create(*args, **kwargs)
        items: list = []
        final = None
        for event in stream:
            etype = getattr(event, "type", None)
            if etype == "response.output_item.done":
                item = getattr(event, "item", None)
                if item is not None:
                    items.append(item)
            elif etype in ("response.completed", "response.incomplete"):
                final = getattr(event, "response", None)
        return _RawShim(_finalize_response(items, final))

    return create


def _wrap_async_raw_create(responses_resource: Any):
    async def create(*args: Any, **kwargs: Any) -> _RawShim:
        kwargs["stream"] = True
        stream = await responses_resource.create(*args, **kwargs)
        items: list = []
        final = None
        async for event in stream:
            etype = getattr(event, "type", None)
            if etype == "response.output_item.done":
                item = getattr(event, "item", None)
                if item is not None:
                    items.append(item)
            elif etype in ("response.completed", "response.incomplete"):
                final = getattr(event, "response", None)
        return _RawShim(_finalize_response(items, final))

    return create


class ChatCodex(ChatOpenAI):
    """Chat model que usa os créditos do plano ChatGPT/Codex.

    Exemplo::

        from langchain_codex import ChatCodex
        model = ChatCodex(model="gpt-5.5")
        print(model.invoke("Olá").content)

    Observações:
    - Usa a Responses API com ``store=False`` (exigência do backend do Codex).
    - Não define ``temperature`` por default (modelos gpt-5.x de reasoning a
      rejeitam); passe explicitamente só se o modelo aceitar.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("base_url", CODEX_BASE_URL)
        kwargs.setdefault("api_key", _PLACEHOLDER_API_KEY)
        kwargs.setdefault("use_responses_api", True)
        kwargs.setdefault("store", False)
        # Reasoning stateless: com store=false, pede o reasoning criptografado
        # para poder reenviá-lo no histórico (mantém a continuidade de raciocínio
        # entre chamadas de ferramenta, sem persistir nada no servidor).
        kwargs.setdefault("include", ["reasoning.encrypted_content"])
        if reasoning_effort is not None:
            kwargs.setdefault("reasoning_effort", reasoning_effort)
        kwargs.setdefault(
            "http_client", httpx.Client(auth=CodexAuth(), timeout=600.0)
        )
        kwargs.setdefault(
            "http_async_client", httpx.AsyncClient(auth=CodexAuth(), timeout=600.0)
        )
        super().__init__(model=model, **kwargs)
        self._install_stream_repair()

    def _install_stream_repair(self) -> None:
        """Envolve ``responses.create`` dos clientes (Codex backend).

        - ``create`` (streaming): repara o evento ``completed`` (output=None).
        - ``with_raw_response.create`` (não-streaming, usado por invoke): força
          stream e agrega num Response completo, preservando o reasoning
          criptografado.
        """
        try:
            sync_res = self.root_client.responses
            sync_res.create = _wrap_sync_create(sync_res.create)
            sync_res.with_raw_response.create = _wrap_sync_raw_create(sync_res)
        except Exception:
            pass
        try:
            async_res = self.root_async_client.responses
            async_res.create = _wrap_async_create(async_res.create)
            async_res.with_raw_response.create = _wrap_async_raw_create(async_res)
        except Exception:
            pass

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        # O backend do Codex não aceita mensagens com role system/developer no
        # `input` ('System messages are not allowed'). Move o texto delas para
        # `instructions` e as remove do `input`.
        inp = payload.get("input")
        if isinstance(inp, list):
            system_texts = []
            kept = []
            for item in inp:
                # store=false: um item de reasoning só pode ser reenviado se vier
                # com `encrypted_content` (reasoning stateless criptografado).
                # Referências nuas (só id rs_...) causam 404 e são descartadas.
                if isinstance(item, dict) and item.get("type") == "reasoning":
                    if item.get("encrypted_content"):
                        kept.append(item)
                    continue
                role = item.get("role") if isinstance(item, dict) else None
                if role in ("system", "developer"):
                    text = _extract_text(item.get("content"))
                    if text:
                        system_texts.append(text)
                else:
                    kept.append(item)
            payload["input"] = kept
            if system_texts:
                existing = payload.get("instructions") or ""
                merged = [t for t in ([existing] + system_texts) if t]
                payload["instructions"] = "\n\n".join(merged)
        # Responses API do Codex também exige `instructions` não-vazio.
        if not payload.get("instructions"):
            payload["instructions"] = _DEFAULT_INSTRUCTIONS
        return payload


def init_codex_chat_model(
    model: str = DEFAULT_MODEL,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
    **kwargs: Any,
) -> ChatCodex:
    """Atalho no estilo ``init_chat_model`` do LangChain."""
    return ChatCodex(model=model, reasoning_effort=reasoning_effort, **kwargs)
