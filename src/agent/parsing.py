"""Strict parsing of JSON responses returned by an LLM."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

from src.exceptions import AgentError

_FENCED_JSON = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class AgentResponse:
    """A validated response from the agent.

    Attributes:
        result: Tool-specific payload.
        confidence: Model confidence in the range ``[0, 1]``.
        explanation: Short human-readable explanation.
    """

    result: Any
    confidence: float
    explanation: str


def _extract_json_object(raw: str) -> str:
    text = raw.strip()
    match = _FENCED_JSON.search(text)
    if match is not None:
        text = match.group(1).strip()

    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            payload, end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return text[index : index + end]

    raise AgentError("LLM вернула ответ без JSON-объекта")


def parse_agent_response(raw: str) -> AgentResponse:
    """Parse and validate a JSON response from an LLM.

    Args:
        raw: Raw model output, optionally wrapped in a markdown code fence.

    Raises:
        AgentError: If the payload is not a valid agent response.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise AgentError("LLM вернула пустой ответ")

    try:
        payload = json.loads(_extract_json_object(raw))
    except json.JSONDecodeError as exc:
        raise AgentError(f"Не удалось разобрать JSON-ответ LLM: {exc}") from exc

    if not isinstance(payload, dict):
        raise AgentError("JSON-ответ LLM должен быть объектом")

    missing = [key for key in ("result", "confidence", "explanation") if key not in payload]
    if missing:
        raise AgentError(f"В ответе LLM нет полей: {', '.join(missing)}")

    result = payload["result"]
    if result is None:
        raise AgentError("Поле result не может быть null")

    confidence = payload["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise AgentError("Поле confidence должно быть числом")
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise AgentError("Поле confidence должно быть в диапазоне от 0 до 1")

    explanation = payload["explanation"]
    if not isinstance(explanation, str) or not explanation.strip():
        raise AgentError("Поле explanation должно быть непустой строкой")

    return AgentResponse(
        result=result,
        confidence=float(confidence),
        explanation=explanation.strip(),
    )
