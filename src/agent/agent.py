"""High-level agent facade."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from src.agent.llm import LLMClient, create_llm_client
from src.agent.parsing import AgentResponse, parse_agent_response
from src.exceptions import AgentError

if TYPE_CHECKING:
    from src.agent.tools import Anomaly, Classification
    from src.models import Expense


class ExpenseAgent:
    """Coordinates prompts, an LLM client and response validation."""

    def __init__(self, llm: LLMClient | None) -> None:
        self.llm = llm

    def request(self, system_prompt: str, user_prompt: str) -> AgentResponse:
        """Send a system/user prompt pair and parse the validated response.

        Raises:
            AgentError: If no LLM is configured or the response is invalid.
        """
        if self.llm is None:
            raise AgentError("LLM не настроена: задайте OPENAI_API_KEY или OLLAMA_HOST")
        raw = self.llm.complete(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        return parse_agent_response(raw)

    def classify_expense(self, description: str) -> Classification:
        """Classify an expense description using the ClassifyExpense tool."""
        from src.agent.tools import ClassifyExpenseTool

        return ClassifyExpenseTool(self).classify(description)

    def detect_anomalies(self, expenses: Sequence[Expense]) -> list[Anomaly]:
        """Detect unusual expenses using the DetectAnomalies tool."""
        from src.agent.tools import DetectAnomaliesTool

        return DetectAnomaliesTool()(expenses)

    def generate_insights(self, expenses: Sequence[Expense]) -> list[str]:
        """Generate insights using the GenerateInsights tool."""
        from src.agent.tools import GenerateInsightsTool

        return GenerateInsightsTool(self)(expenses)


def create_agent(
    llm: LLMClient | None = None,
    env: Mapping[str, str] | None = None,
) -> ExpenseAgent:
    """Build an agent from an injected client or environment configuration."""
    if llm is None:
        llm = create_llm_client(env=env)
    return ExpenseAgent(llm)
