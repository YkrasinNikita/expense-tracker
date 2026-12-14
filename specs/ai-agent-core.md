# Спека: ядро ИИ-агента

## 1. Цель

Подготовить безопасный фундамент для ИИ-функций: абстракцию LLM-клиента,
промпты и строгий разбор JSON-ответов. Инструменты `ClassifyExpense`,
`DetectAnomalies` и `GenerateInsights` будут реализованы в отдельных фичах поверх
этого слоя.

## 2. Требования

- поддержка OpenAI-совместимого API и Ollama через один клиент;
- работа без API-ключа: `create_llm_client` возвращает `None`, приложение не падает;
- явно выбранный провайдер без конфигурации — понятная ошибка;
- никаких сетевых вызовов в тестах;
- строгая валидация ответа LLM: JSON, поля, границы `confidence`;
- поддержка markdown-обёртки ```json ... ```;
- ошибки LLM выражаются `AgentError`, а не сырыми исключениями SDK.

## 3. Конфигурация

| Переменная | Значение |
|---|---|
| `EXPENSE_LLM_PROVIDER` | `auto` (default), `openai`, `ollama`, `none` |
| `OPENAI_API_KEY` | ключ OpenAI |
| `OPENAI_MODEL` | default `gpt-4o-mini` |
| `OPENAI_BASE_URL` | альтернативный endpoint |
| `OLLAMA_HOST` | default `http://localhost:11434` |
| `OLLAMA_MODEL` | default `llama3.1` |

Приоритет `auto`: OpenAI → Ollama → без LLM.

## 4. Контракт

### `LLMClient`

```python
class LLMClient(Protocol):
    def complete(self, messages: Sequence[dict[str, str]], *, temperature: float = 0.0) -> str: ...
```

### `OpenAIChatClient`

- создаёт клиент `openai.OpenAI` лениво;
- принимает готовый клиент через параметр `client` (для тестов);
- при отсутствии пакета `openai` выбрасывает `AgentError`;
- сетевые ошибки и пустой ответ оборачивает в `AgentError`.

### `parse_agent_response`

Вход: строка. Выход: `AgentResponse(result, confidence, explanation)`.

Правила:

- принимает чистый JSON, JSON в markdown-блоке и JSON с текстом вокруг;
- `result` обязателен и не равен `null`;
- `confidence` — число (не `bool`) в диапазоне `[0, 1]`;
- `explanation` — непустая строка;
- иначе `AgentError`.

### `ExpenseAgent.request`

Отправляет system+user сообщения в LLM и возвращает `AgentResponse`.
Без LLM выбрасывает `AgentError("LLM не настроена")`.

## 5. Acceptance criteria

### AC-1. Парсинг чистого JSON

**Дано** `{"result":"Транспорт","confidence":0.9,"explanation":"Такси"}`.
**Когда** вызывается `parse_agent_response`.
**Тогда** поля доступны, `confidence == 0.9`.

### AC-2. Markdown-обёртка

**Дано** текст с ```json ... ```.
**Когда** вызывается парсер.
**Тогда** JSON извлекается и валидируется.

### AC-3. Невалидный ответ

**Дано** не-JSON, отсутствует поле, `confidence = 1.5`, `confidence = "0.9"`,
`confidence = true`, `result = null`, пустой `explanation`.
**Когда** вызывается парсер.
**Тогда** выбрасывается `AgentError`.

### AC-4. Выбор провайдера

- пустое окружение → `None`;
- `OPENAI_API_KEY` → клиент OpenAI с этой моделью;
- только `OLLAMA_HOST` → клиент с `base_url=<host>/v1` и ключом `ollama`;
- `EXPENSE_LLM_PROVIDER=none` → `None`;
- `EXPENSE_LLM_PROVIDER=openai` без ключа → `AgentError`;
- неизвестный провайдер → `AgentError`.

### AC-5. Ошибки клиента

**Дано** SDK выбрасывает исключение или возвращает пустой content.
**Когда** вызывается `complete`.
**Тогда** выбрасывается `AgentError`, исходное исключение сохраняется в `__cause__`.

### AC-6. Запрос агента

**Дано** `FakeLLM` с валидным JSON.
**Когда** вызывается `ExpenseAgent.request`.
**Тогда** LLM получает `system` и `user` сообщения, возвращается `AgentResponse`.

## 6. План тестов

- `tests/test_agent_parsing.py` — AC-1..AC-3;
- `tests/test_llm.py` — AC-4..AC-5;
- `tests/test_agent.py` — AC-6, `create_agent`;
- `tests/test_prompts.py` — категории, JSON-контракт, ограничения.

## 7. Вне фичи

- конкретные инструменты классификации/аномалий/инсайтов;
- интеграция с CLI;
- потоковый вывод и function calling.
