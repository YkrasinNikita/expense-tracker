import pytest

from src.agent.agent import ExpenseAgent, create_agent
from src.agent.parsing import AgentResponse
from src.exceptions import AgentError


def test_agent_without_llm_raises() -> None:
    agent = ExpenseAgent(None)

    with pytest.raises(AgentError, match="не настроена"):
        agent.request("system", "user")


def test_agent_request_parses_response(make_fake_llm) -> None:
    llm = make_fake_llm('{"result": "ok", "confidence": 0.7, "explanation": "fine"}')
    agent = ExpenseAgent(llm)

    response = agent.request("system prompt", "user prompt")

    assert response == AgentResponse(result="ok", confidence=0.7, explanation="fine")
    assert llm.calls == [
        [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "user prompt"},
        ]
    ]


def test_create_agent_uses_injected_llm(fake_llm) -> None:
    agent = create_agent(llm=fake_llm, env={})

    assert agent.llm is fake_llm


def test_create_agent_without_configuration() -> None:
    agent = create_agent(env={})

    assert agent.llm is None
