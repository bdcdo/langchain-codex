"""Camada 1 — autenticação.

Empresta o token OAuth do ChatGPT/Codex CLI gravado em ``~/.codex/auth.json``
e o renova automaticamente quando perto de expirar. Toda a lógica de
borrow/refresh é reimplementada aqui (sem dependências extras além de ``httpx``);
a referência é o plugin MIT ``simonw/llm-openai-via-codex``, do qual a rotina de
``borrow_codex_key`` é uma reimplementação fiel.

``CodexAuth`` é um ``httpx.Auth`` que injeta o ``Authorization`` e o
``ChatGPT-Account-ID`` em **cada** requisição, re-emprestando o token a cada
chamada — isso cobre runs longos em que o access token expira no meio do
caminho.
"""

from __future__ import annotations

import base64
import json
import os
import time
from typing import Generator, Optional, Tuple

import httpx

CODEX_BASE_URL = "https://chatgpt.com/backend-api/codex"
REFRESH_URL = "https://auth.openai.com/oauth/token"
# client_id público do Codex CLI (mesmo usado pelo `codex login`).
CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
REFRESH_SKEW_SECONDS = 30


class BorrowKeyError(Exception):
    """Falha ao emprestar/renovar o token do Codex."""


def _auth_path() -> str:
    codex_home = os.environ.get("CODEX_HOME", os.path.expanduser("~/.codex"))
    path = os.path.join(codex_home, "auth.json")
    if not os.path.exists(path):
        raise BorrowKeyError(
            f"Arquivo de auth do Codex não encontrado em {path}. "
            "Rode `codex login` primeiro."
        )
    return path


def _read_auth(path: str) -> dict:
    with open(path) as f:
        data = json.load(f)
    if data.get("auth_mode") != "chatgpt":
        raise BorrowKeyError(
            f"auth_mode esperado 'chatgpt', mas veio '{data.get('auth_mode')}'. "
            "Esta biblioteca só suporta login OAuth do ChatGPT (plano Codex)."
        )
    return data


def _write_auth(path: str, data: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def _jwt_exp(token: str) -> Optional[int]:
    """Lê o claim ``exp`` do JWT sem validar assinatura (só base64 do payload)."""
    try:
        payload_b64 = token.split(".")[1]
        payload_b64 += "=" * (-len(payload_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(payload_b64))
        return payload.get("exp")
    except Exception:
        return None


def _refresh(refresh_token: str) -> dict:
    body = {
        "client_id": CLIENT_ID,
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
    }
    try:
        resp = httpx.post(
            REFRESH_URL,
            json=body,
            headers={"Content-Type": "application/json"},
            timeout=30.0,
        )
    except httpx.HTTPError as e:
        raise BorrowKeyError(f"Falha de rede no refresh do token: {e}") from None

    if resp.status_code != 200:
        error_code = None
        try:
            error_code = resp.json().get("error")
        except Exception:
            pass
        if error_code in (
            "refresh_token_expired",
            "refresh_token_reused",
            "refresh_token_invalidated",
        ):
            raise BorrowKeyError(
                f"Refresh token inválido ({error_code}). "
                "Rode `codex login` para reautenticar."
            ) from None
        raise BorrowKeyError(
            f"Falha no refresh do token (HTTP {resp.status_code}): {resp.text}"
        ) from None

    return resp.json()


def borrow_codex_key() -> Tuple[str, Optional[str]]:
    """Retorna ``(access_token, account_id)`` emprestado do Codex CLI.

    Renova automaticamente via refresh token quando o access token está
    expirado ou perto de expirar (margem de ``REFRESH_SKEW_SECONDS``),
    reescrevendo ``auth.json`` de forma atômica.
    """
    auth_path = _auth_path()
    data = _read_auth(auth_path)

    tokens = data.get("tokens")
    if not tokens or not tokens.get("access_token"):
        raise BorrowKeyError(
            "Nenhum token do ChatGPT em auth.json. Rode `codex login` primeiro."
        )

    access_token = tokens["access_token"]
    account_id = tokens.get("account_id")
    exp = _jwt_exp(access_token)

    if exp is not None and time.time() < (exp - REFRESH_SKEW_SECONDS):
        return access_token, account_id

    refresh_token = tokens.get("refresh_token")
    if not refresh_token:
        raise BorrowKeyError(
            "Sem refresh token disponível. Rode `codex login` para reautenticar."
        )

    new_tokens = _refresh(refresh_token)
    for key in ("access_token", "id_token", "refresh_token"):
        if new_tokens.get(key):
            tokens[key] = new_tokens[key]

    data["tokens"] = tokens
    data["last_refresh"] = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
    _write_auth(auth_path, data)

    return tokens["access_token"], account_id


class CodexAuth(httpx.Auth):
    """``httpx.Auth`` que injeta credenciais frescas do Codex a cada request.

    Serve para fluxos síncronos e assíncronos: o ``auth_flow`` re-empresta o
    token (renovando se preciso) antes de cada requisição, então o cliente HTTP
    nunca usa um access token expirado, mesmo em sessões longas.
    """

    def auth_flow(
        self, request: httpx.Request
    ) -> Generator[httpx.Request, httpx.Response, None]:
        token, account_id = borrow_codex_key()
        request.headers["Authorization"] = f"Bearer {token}"
        if account_id:
            request.headers["ChatGPT-Account-ID"] = account_id
        yield request
