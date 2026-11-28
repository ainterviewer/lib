import asyncio
from types import SimpleNamespace

import pytest

from ainterviewer.exceptions import EmptyReplyError, StructuredOutputError
from ainterviewer.interview_guides.questions import QuestionBase
from ainterviewer.lpm import clients
from ainterviewer.lpm.clients import openrouter_model_kwargs
from ainterviewer.lpm.types import CustomToken, Message, MessageRole


def test_gpt_oss_prefers_bedrock_eu():
    assert openrouter_model_kwargs("openrouter:openai/gpt-oss-120b") == {
        "extra_body": {"provider": {"order": ["amazon-bedrock/eu-west-1"]}}
    }


def test_other_models_use_openrouter_routing():
    assert openrouter_model_kwargs("openrouter:z-ai/glm-5.3-flash") == {}


def _completion(finish_reason="stop", **message):
    """A minimal completion with one choice carrying `message`."""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(**message), finish_reason=finish_reason
            )
        ]
    )


def _text_chat(monkeypatch, finish_reason="stop", **message):
    async def acompletion(**kwargs):
        return _completion(finish_reason, **message)

    monkeypatch.setattr(clients, "acompletion", acompletion)
    return asyncio.run(
        clients.chat(
            [Message(role=MessageRole.USER, content="Hi")], model="openai:test"
        )
    )


def _structured_chat(monkeypatch, **message):
    async def acompletion(**kwargs):
        return _completion(**message)

    monkeypatch.setattr(clients, "acompletion", acompletion)
    return asyncio.run(
        clients.chat(
            [Message(role=MessageRole.USER, content="Hi")],
            model="openai:test",
            response_format=QuestionBase,
        )
    )


def test_structured_chat_returns_the_parsed_model(monkeypatch):
    question = QuestionBase(main_question="How do you get to work?")
    assert _structured_chat(monkeypatch, parsed=question) is question


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ({"parsed": None, "refusal": "I can't help with that."}, "I can't help"),
        ({"parsed": None, "refusal": None}, "no parsable output"),
        ({"content": "{}"}, "no parsable output"),
    ],
)
def test_structured_chat_raises_when_nothing_parsed(monkeypatch, message, reason):
    # Returning None here used to surface as an AttributeError in the caller.
    with pytest.raises(StructuredOutputError, match=reason):
        _structured_chat(monkeypatch, **message)


def _sent_kwargs(monkeypatch, model: str, **chat_kwargs) -> dict:
    """The arguments `chat()` hands the provider for one plain call."""
    sent: dict = {}

    async def acompletion(**kwargs):
        sent.update(kwargs)
        return _completion(content="Hello")

    monkeypatch.setattr(clients, "acompletion", acompletion)
    asyncio.run(
        clients.chat(
            [Message(role=MessageRole.USER, content="Hi")],
            model=model,
            **chat_kwargs,
        )
    )
    return sent


def test_vllm_calls_get_the_max_tokens_ceiling(monkeypatch):
    monkeypatch.setattr(clients.settings.llm, "vllm_max_tokens", 4096)
    assert _sent_kwargs(monkeypatch, "openai/gpt-oss-120b")["max_tokens"] == 4096


def test_a_callers_max_tokens_wins_over_the_ceiling(monkeypatch):
    monkeypatch.setattr(clients.settings.llm, "vllm_max_tokens", 4096)
    sent = _sent_kwargs(monkeypatch, "openai/gpt-oss-120b", max_tokens=200)
    assert sent["max_tokens"] == 200


def test_no_ceiling_when_switched_off(monkeypatch):
    monkeypatch.setattr(clients.settings.llm, "vllm_max_tokens", None)
    assert "max_tokens" not in _sent_kwargs(monkeypatch, "openai/gpt-oss-120b")


def test_hosted_providers_get_no_ceiling(monkeypatch):
    monkeypatch.setattr(clients.settings.llm, "vllm_max_tokens", 4096)
    assert "max_tokens" not in _sent_kwargs(monkeypatch, "openai:gpt-5-mini")


def test_vllm_calls_reason_at_the_configured_effort(monkeypatch):
    monkeypatch.setattr(clients.settings.llm, "vllm_reasoning_effort", "low")
    sent = _sent_kwargs(monkeypatch, "openai/gpt-oss-120b")
    assert sent["reasoning_effort"] == "low"


def test_a_callers_reasoning_effort_wins(monkeypatch):
    monkeypatch.setattr(clients.settings.llm, "vllm_reasoning_effort", "low")
    sent = _sent_kwargs(monkeypatch, "openai/gpt-oss-120b", reasoning_effort="high")
    assert sent["reasoning_effort"] == "high"


def test_reasoning_effort_left_to_the_model_when_unset(monkeypatch):
    monkeypatch.setattr(clients.settings.llm, "vllm_reasoning_effort", None)
    assert "reasoning_effort" not in _sent_kwargs(monkeypatch, "openai/gpt-oss-120b")


@pytest.mark.parametrize(
    ("model", "self_hosted"),
    [
        ("gpt-oss-120b", True),
        ("openai/gpt-oss-120b", True),
        ("openrouter:openai/gpt-oss-120b", False),
        ("openai:gpt-5", False),
        ("gemini:gemini-3-flash", False),
        ("alex:glm-5.3-flash", False),
    ],
)
def test_models_without_a_provider_are_self_hosted(model, self_hosted):
    assert clients.is_self_hosted(model) is self_hosted


def _routed_to(monkeypatch, model: str) -> str:
    """The model `chat` hands any-llm for `model`: prefixed `vllm:` when it
    goes to the self-hosted server."""
    sent: list[str] = []

    async def acompletion(**kwargs):
        sent.append(kwargs["model"])
        return _completion(content="Hi")

    monkeypatch.setattr(clients, "acompletion", acompletion)
    asyncio.run(
        clients.chat([Message(role=MessageRole.USER, content="Hi")], model=model)
    )
    return sent[0]


@pytest.mark.parametrize("prefix", clients.PROVIDERS)
def test_every_hosted_prefix_has_its_own_client(monkeypatch, prefix):
    """What the warm-up calls hosted, `chat` never sends to vLLM."""
    assert not _routed_to(monkeypatch, f"{prefix}some-model").startswith("vllm:")


@pytest.mark.parametrize(
    ("model", "sent_as"),
    [
        ("openrouter:openai/gpt-oss-120b", "openrouter:openai/gpt-oss-120b"),
        ("openai:gpt-5", "openai:gpt-5"),
        ("gemini:gemini-3-flash", "gemini:gemini-3-flash"),
        # An OpenAI-compatible endpoint of its own.
        ("alex:glm-5.3-flash", "openai:glm-5.3-flash"),
        ("gpt-oss-120b", "vllm:gpt-oss-120b"),
        ("openai/gpt-oss-120b", "vllm:openai/gpt-oss-120b"),
    ],
)
def test_each_model_is_sent_to_its_provider(monkeypatch, model, sent_as):
    assert _routed_to(monkeypatch, model) == sent_as


def test_alex_models_go_to_the_alexandra_endpoint(monkeypatch):
    sent = _sent_kwargs(monkeypatch, "alex:glm-5.3-flash")
    assert sent["api_base"] == "https://inference.alexandra.dk/v1"
    assert sent["extra_body"] == {"chat_template_kwargs": {"clear_thinking": True}}


def test_gemini_gets_no_system_messages(monkeypatch):
    sent: dict = {}

    async def acompletion(**kwargs):
        sent.update(kwargs)
        return _completion(content="Hi")

    monkeypatch.setattr(clients, "acompletion", acompletion)
    asyncio.run(
        clients.chat(
            [
                Message(role=MessageRole.SYSTEM, content="Be brief"),
                Message(role=MessageRole.USER, content="Hi"),
            ],
            model="gemini:gemini-3-flash",
        )
    )
    assert [message["role"] for message in sent["messages"]] == [
        MessageRole.USER,
        MessageRole.USER,
    ]


@pytest.mark.parametrize(
    ("model", "effort"),
    [
        ("openrouter:openai/gpt-oss-120b", "low"),
        ("openai:gpt-5", "none"),
        ("alex:glm-5.3-flash", "low"),
    ],
)
def test_providers_set_a_default_reasoning_effort(monkeypatch, model, effort):
    assert _sent_kwargs(monkeypatch, model)["reasoning_effort"] == effort


@pytest.mark.parametrize(
    "model",
    [
        "openrouter:openai/gpt-oss-120b",
        "openai:gpt-5",
        "alex:glm-5.3-flash",
        "gpt-oss-120b",
    ],
)
def test_a_callers_arguments_win_on_every_provider(monkeypatch, model):
    sent = _sent_kwargs(monkeypatch, model, reasoning_effort="high")
    assert sent["reasoning_effort"] == "high"


@pytest.mark.parametrize("token", list(CustomToken))
def test_a_custom_token_comes_back_as_it_is(monkeypatch, token):
    """The interview loop compares replies against them."""
    assert _text_chat(monkeypatch, content=f" {token}\n") == token


@pytest.mark.parametrize(
    "content",
    [
        None,
        "",
        " \n",
        # Nothing left once sanitized.
        '""',
        "Q:",
    ],
)
def test_an_empty_reply_is_raised(monkeypatch, content):
    """Returned as "", it would be asked as a probe or stand in for the
    question it was to reformulate."""
    with pytest.raises(EmptyReplyError, match="finish reason 'length'"):
        _text_chat(monkeypatch, finish_reason="length", content=content)


def test_an_empty_reply_says_what_the_model_refused(monkeypatch):
    with pytest.raises(EmptyReplyError, match="I can't help"):
        _text_chat(monkeypatch, content=None, refusal="I can't help with that.")


def test_a_stop_sequence_reaches_the_provider(monkeypatch):
    """`chat` has no parameter of its own for it; any-llm's is passed on."""
    assert _sent_kwargs(monkeypatch, "openai:gpt-5", stop=["\n"])["stop"] == ["\n"]


def test_a_callers_extra_body_keeps_the_providers(monkeypatch):
    """OpenRouter's provider routing is not lost to the caller's own
    `extra_body`."""
    sent = _sent_kwargs(
        monkeypatch, "openrouter:openai/gpt-oss-120b", extra_body={"top_k": 3}
    )
    assert sent["extra_body"] == {
        "provider": {"order": ["amazon-bedrock/eu-west-1"]},
        "top_k": 3,
    }


def test_a_callers_extra_body_wins_key_by_key(monkeypatch):
    sent = _sent_kwargs(
        monkeypatch,
        "alex:glm-5.3-flash",
        extra_body={"chat_template_kwargs": {"clear_thinking": False}},
    )
    assert sent["extra_body"] == {"chat_template_kwargs": {"clear_thinking": False}}
