# Expense Tracker AI

Учебный проект: CLI-трекер расходов с ИИ-аналитикой на Python.

Проект разрабатывается по SDD и TDD: у каждой фичи есть спека в `specs/`,
тесты в `tests/` и отдельная ветка `feature/<slug>`. Правила процесса описаны
в [CONTRIBUTING.md](CONTRIBUTING.md), контракт ИИ-агента — в [agents.md](agents.md).

## Возможности

- добавление, просмотр, редактирование и удаление расходов;
- автоматическая категоризация по описанию (LLM + эвристический fallback);
- поиск аномальных трат;
- генерация инсайтов по расходам;
- импорт и экспорт CSV;
- отчёт по категориям за месяц;
- работа без API-ключа: детерминированные инструменты доступны всегда.

## Установка

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements-dev.txt
```

Для реальной LLM-категоризации установите `openai` (он уже в `requirements.txt`)
и задайте ключ:

```bash
set OPENAI_API_KEY=sk-...
```

Либо используйте локальную Ollama:

```bash
set EXPENSE_LLM_PROVIDER=ollama
set OLLAMA_HOST=http://localhost:11434
set OLLAMA_MODEL=llama3.1
```

Без ключа приложение работает в эвристическом режиме.

## Использование

```bash
# добавить расход; категория определится автоматически
python cli.py add --amount 500 --description "Яндекс.Такси от дома до работы"

# добавить расход с явной категорией
python cli.py add --amount 1200 --category "Продукты питания" --description "Пятёрочка"

# список расходов
python cli.py list
python cli.py list --from 2024-01-01 --to 2024-01-31 --category Транспорт

# редактирование и удаление
python cli.py edit 1 --amount 550
python cli.py delete 1

# импорт/экспорт
python cli.py export --output expenses.csv
python cli.py import --input expenses.csv

# аналитика
python cli.py analyze --period 2024-01
python cli.py analyze --period 2024-01 --json

# месячный отчёт
python cli.py report --period 2024-01
python cli.py report --period 2024-01 --json
```

Путь к базе по умолчанию — `~/.expense-tracker/expenses.db`. Его можно изменить
флагом `--db` или переменной `EXPENSE_TRACKER_DB`.

Подробное руководство с примерами всех команд — в [USAGE.md](USAGE.md).

## Разработка

```bash
pytest --cov=src --cov-report=term-missing --cov-fail-under=90
ruff check .
```

Структура:

```
├── agents.md              # контракт ИИ-агента
├── CONTRIBUTING.md        # процесс разработки
├── cli.py                 # точка входа python cli.py
├── specs/                 # спеки фич
├── reviews/               # замечания ревью по веткам
├── src/
│   ├── agent/             # LLM-клиент, промпты, инструменты
│   ├── services/          # бизнес-логика, CSV, аналитика
│   ├── cli.py
│   ├── database.py
│   └── models.py
└── tests/
```
