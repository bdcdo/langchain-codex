# langchain-codex

Usa os **créditos do plano ChatGPT/Codex** como backend de LLM em projetos
Python — tanto no LangChain quanto no SDK `openai` puro — "emprestando" o token
OAuth do Codex CLI (`~/.codex/auth.json`) e falando com o backend
`https://chatgpt.com/backend-api/codex` via Responses API.

> **Aviso.** Isto não é o uso oficial da API da OpenAI: emprestar o token do
> Codex CLI para tráfego fora da CLI é uma zona cinzenta dos termos de serviço.
> Use por conta e risco, apenas em máquina confiável. O token tem valor de
> credencial — trate-o como senha. Projeto de uso pessoal; não é uma integração
> oficial nem endossada pela LangChain ou pela OpenAI. A ideia de auth é uma
> reimplementação do plugin MIT [`simonw/llm-openai-via-codex`](https://github.com/simonw/llm-openai-via-codex).

## Pré-requisitos

- `codex login` já autenticado com uma conta ChatGPT (plano que inclua Codex).
- Python ≥ 3.11.

## Instalação

```bash
uv sync                 # core
uv sync --extra demo    # + dependências da demo deep_research
```

## Uso

### LangChain

```python
from langchain_codex import ChatCodex

model = ChatCodex(model="gpt-5.5")          # reasoning_effort="medium" por default
print(model.invoke("Responda só: ok").content)
```

`ChatCodex` é uma subclasse de `ChatOpenAI`, então funciona em qualquer lugar que
aceite um chat model do LangChain (LCEL, LangGraph, deepagents, `bind_tools`,
`with_structured_output`, etc.).

### SDK `openai` puro (framework-agnostic)

```python
from langchain_codex import codex_openai_client

client = codex_openai_client()
resp = client.responses.create(model="gpt-5.5", input="Olá")
print(resp.output_text)
```

### Configuração

A maior parte da configuração é **config normal do LangChain**: como `ChatCodex`
herda de `ChatOpenAI`, qualquer parâmetro do `ChatOpenAI` passa direto
(`max_tokens`, `timeout`, `max_retries`, `model_kwargs`, etc.). O pacote só
fixa os defaults que o backend do Codex exige (`use_responses_api=True`,
`store=False`, Responses API com stream, reasoning criptografado).

```python
ChatCodex(
    model="gpt-5.5",            # ou gpt-5.4, gpt-5.4-mini, gpt-5.3-codex, gpt-5.2
    reasoning_effort="xhigh",   # "minimal" < "low" < "medium" < "high" < "xhigh"
    max_tokens=4096,            # qualquer kwarg do ChatOpenAI
    timeout=600,
)
```

O **default de `reasoning_effort` é `"xhigh"`** (o máximo do Codex) — toda
instância já vem no reasoning máximo. Para baixar num caso específico, passe
outro nível; para desligar, `reasoning_effort=None`.

### Modelos disponíveis na sua conta

```python
from langchain_codex import list_codex_models
print(list_codex_models())   # ex.: ['gpt-5.5', 'gpt-5.4', 'gpt-5.4-mini', ...]
```

## Demo: deep research com deepagents

`examples/deep_research/` é uma adaptação do exemplo oficial do
[deepagents](https://github.com/langchain-ai/deepagents/tree/main/examples/deep_research),
trocando o modelo por `ChatCodex`. Precisa de uma `TAVILY_API_KEY`.

```bash
uv sync --extra demo
cp examples/deep_research/.env.example examples/deep_research/.env   # e preencha a chave
uv run python examples/deep_research/run.py "What are the latest developments in small language models in 2025?"
```

## Como funciona

- `auth.py` — `borrow_codex_key()` lê e renova o token; `CodexAuth(httpx.Auth)`
  injeta `Authorization` + `ChatGPT-Account-ID` a cada request (cobre expiração
  em runs longos).
- `client.py` — `codex_openai_client()` / `codex_async_openai_client()` e
  `list_codex_models()`.
- `chat_models.py` — `ChatCodex(ChatOpenAI)` com Responses API, `store=False` e
  `reasoning_effort`; sem `temperature` por default (modelos gpt-5.x a rejeitam).

### Particularidades do backend do Codex (e como o `ChatCodex` lida)

O endpoint `backend-api/codex` é mais restrito que a Responses API pública. O
`ChatCodex` contorna cada exigência automaticamente:

- **`instructions` obrigatório** — system prompt vai sempre no campo
  `instructions` (com um default quando não há system message).
- **Mensagens `system`/`developer` proibidas no `input`** — o `ChatCodex` move o
  texto delas para `instructions` e as remove do `input`.
- **`stream=True` obrigatório** — o `invoke()` força streaming no HTTP por baixo
  e agrega os eventos num `Response` completo.
- **`store=False` + reasoning criptografado** — como nada é persistido no
  servidor, o `ChatCodex` pede `include=["reasoning.encrypted_content"]` e
  reenvia o reasoning criptografado no histórico. Isso preserva a continuidade
  de raciocínio do modelo entre as chamadas de ferramenta (importante em loops
  agênticos como o deep research), sem persistir nada. Referências nuas de
  reasoning (sem `encrypted_content`) são descartadas para evitar erro 404.

Usando os clientes do `client.py` (SDK puro), você é responsável por mandar
`stream=True`, `store=False`, `instructions` e `input` como **lista** — o
`ChatCodex` é quem cuida disso para você no caminho LangChain.
