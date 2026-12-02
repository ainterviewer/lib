from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast, overload

import any_llm
import openai
import requests
from any_llm import acompletion
from any_llm.types.completion import ChatCompletion
from pydantic import BaseModel, SecretStr

from ainterviewer.exceptions import (
    EmptyReplyError,
    ModelUnavailable,
    StructuredOutputError,
    UnavailableReason,
)
from ainterviewer.lpm.types import Message, Temperature
from ainterviewer.lpm.utils import map_system_to_user
from ainterviewer.settings import api_keys, settings
from ainterviewer.utils import encode_image

# Provider routing for OpenRouter models that need it, keyed by the model name
# without the `openrouter:` prefix. Any other model is left to OpenRouter's own
# routing: a preferred provider that does not serve the model only adds a
# failed attempt before the fallback.
OPENROUTER_PROVIDERS: dict[str, dict[str, Any]] = {
    "openai/gpt-oss-120b": {"order": ["amazon-bedrock/eu-west-1"]},
}


def openrouter_model_kwargs(model: str) -> dict[str, Any]:
    """The extra request arguments `model` takes on OpenRouter."""
    provider = OPENROUTER_PROVIDERS.get(model.removeprefix("openrouter:"))
    return {"extra_body": {"provider": provider}} if provider else {}


#: The extra request arguments of models on the Alexandra Institute's
#: endpoint, keyed by the model name without the `alex:` prefix.
ALEX_MODEL_KWARGS: dict[str, dict[str, Any]] = {
    "glm-5.3-flash": {
        "reasoning_effort": "low",
        "extra_body": {"chat_template_kwargs": {"clear_thinking": True}},
    },
    "qwen3.8-flash-next": {
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    },
}


def _vllm_kwargs(_name: str) -> dict[str, Any]:
    """The self-hosted model's request arguments, as settings have them now."""
    # TODO: re-enable once logit bias is validated against gpt-oss-120b in
    # staging: get_extra_model_kwargs(model, response_format is not None)
    kwargs: dict[str, Any] = {}
    if settings.llm.vllm_max_tokens is not None:
        kwargs["max_tokens"] = settings.llm.vllm_max_tokens
    if settings.llm.vllm_reasoning_effort is not None:
        kwargs["reasoning_effort"] = settings.llm.vllm_reasoning_effort
    return kwargs


def _without_system_role(messages: list[Message]) -> list[Message]:
    """`messages` with system messages sent as the user's, for Gemini."""
    return [
        {"role": map_system_to_user(message["role"]), "content": message["content"]}
        for message in messages
    ]


def _no_kwargs(_name: str) -> Mapping[str, Any]:
    return {}


def _unchanged(messages: list[Message]) -> list[Message]:
    return messages


@dataclass(frozen=True, kw_only=True)
class Provider:
    """How `chat` reaches the models behind one prefix.

    `defaults` and `model_defaults` are defaults only: an argument the caller
    passes wins, `extra_body` key by key. The model, key, base URL and client
    arguments are the provider's, whatever the caller passes.
    """

    #: The any-llm provider the model is sent to, by its name there.
    any_llm: str
    #: The API key, read on every call.
    api_key: Callable[[], SecretStr]
    #: The API's base URL, when any-llm does not know it; a callable is read
    #: on every call.
    api_base: str | Callable[[], str] | None = None
    #: Request arguments for every model of the provider.
    defaults: Mapping[str, Any] = field(default_factory=dict)
    #: Request arguments for one model, by its name without our prefix; over
    #: `defaults`.
    model_defaults: Callable[[str], Mapping[str, Any]] = _no_kwargs
    #: The messages as the provider takes them.
    prepare: Callable[[list[Message]], list[Message]] = _unchanged
    #: Arguments for the SDK's client.
    client_args: Mapping[str, Any] | None = None

    def connection(self, name: str) -> dict[str, Any]:
        """The arguments that send model `name` to this provider."""
        connection: dict[str, Any] = {
            "model": f"{self.any_llm}:{name}",
            "api_key": self.api_key().get_secret_value(),
        }
        if self.api_base is not None:
            connection["api_base"] = (
                self.api_base() if callable(self.api_base) else self.api_base
            )
        if self.client_args is not None:
            connection["client_args"] = dict(self.client_args)
        return connection


#: The hosted providers, by the prefix that sends a model to each. A model
#: with none of these prefixes goes to `SELF_HOSTED`, and so `is_self_hosted`
#: tells the backend's warm-up which models need the EC2 instance.
PROVIDERS: dict[str, Provider] = {
    "openrouter:": Provider(
        any_llm="openrouter",
        api_key=lambda: api_keys.openrouter_api_key,
        defaults={"reasoning_effort": "low"},
        model_defaults=openrouter_model_kwargs,
    ),
    "openai:": Provider(
        any_llm="openai",
        api_key=lambda: api_keys.openai_api_key,
        defaults={"reasoning_effort": "none"},
    ),
    "gemini:": Provider(
        any_llm="gemini",
        api_key=lambda: api_keys.google_ai_api_key,
        prepare=_without_system_role,
    ),
    "alex:": Provider(
        any_llm="openai",
        api_key=lambda: api_keys.alex_api_key,
        api_base="https://inference.alexandra.dk/v1",
        model_defaults=lambda name: ALEX_MODEL_KWARGS.get(name, {}),
    ),
}

#: The vLLM server behind our EC2 proxy.
SELF_HOSTED = Provider(
    any_llm="vllm",
    api_key=lambda: api_keys.vllm_api_key,
    api_base=lambda: settings.llm.vllm_api_base,
    model_defaults=_vllm_kwargs,
    # No retries in the SDK. Our proxy answers a cold start with a 503 and
    # `Retry-After`, which the SDK honours twice over -- a minute and a half
    # of silence per call before anyone hears of it, and then the next call
    # does the same. Raised at once as `ModelUnavailable`, the caller can tell
    # the respondent and decide how long to wait.
    client_args={"max_retries": 0},
)


def _provider(model: str) -> tuple[Provider, str]:
    """The provider `chat` sends `model` to, and the model's name without our
    prefix."""
    for prefix, provider in PROVIDERS.items():
        if model.startswith(prefix):
            return provider, model.removeprefix(prefix)
    return SELF_HOSTED, model


def is_self_hosted(model: str) -> bool:
    """Whether `chat` sends `model` to the self-hosted vLLM server."""
    return _provider(model)[0] is SELF_HOSTED


def _merged(*layers: Mapping[str, Any]) -> dict[str, Any]:
    """The layers' arguments, each over the ones before; `extra_body` is
    merged key by key rather than replaced."""
    merged: dict[str, Any] = {}
    for layer in layers:
        extra_body = {
            **(merged.get("extra_body") or {}),
            **(layer.get("extra_body") or {}),
        }
        merged |= layer
        if extra_body:
            merged["extra_body"] = extra_body
    return merged


#: Seconds to wait on a provider that said it cannot serve now (a 503 or a 429)
#: without saying for how long.
DEFAULT_RETRY_AFTER = 10

# The codes our EC2 proxy puts on what it refuses (`Refusal` in the proxy
# repo). The OpenAI SDK reads `code` off an error body and any-llm carries it
# on, so they arrive as the error's `code`.
_PROXY_REFUSALS = {
    "capacity_starting": UnavailableReason.STARTING,
    "capacity_busy": UnavailableReason.BUSY,
    "capacity_unavailable": UnavailableReason.DOWN,
    "inference_disabled": UnavailableReason.DOWN,
}


def model_unavailable(error: Exception, model: str) -> ModelUnavailable | None:
    """`error` as a `ModelUnavailable`, when it is a provider saying it cannot
    serve now (503) or will not for a while (429); None for anything else.

    Reads the error by attribute -- `status_code`, `code`, the response's
    `Retry-After` -- which any-llm's unified errors and the OpenAI SDK's own
    both carry, so it holds whether or not unified exceptions are on.

    A refusal the proxy says is final is `DOWN`, with no `retry_after`. Any
    other 503 or 429 is worth waiting for, if not for how long it said, then
    for `DEFAULT_RETRY_AFTER`: a hosted provider that is overloaded says so
    with a bare 503 as often as with a header.
    """
    if getattr(error, "status_code", None) not in (429, 503):
        return None

    reason = _PROXY_REFUSALS.get(str(getattr(error, "code", None)))
    detail = _error_detail(error)

    if reason is UnavailableReason.DOWN:
        return ModelUnavailable(model, reason, retry_after=None, detail=detail)

    return ModelUnavailable(
        model,
        reason or UnavailableReason.BUSY,
        retry_after=_retry_after(error) or DEFAULT_RETRY_AFTER,
        detail=detail,
    )


def _sources(error: Exception) -> list[object]:
    """The error and the SDK error any-llm wrapped, which keeps the response."""
    original = getattr(error, "original_exception", None)
    return [error] if original is None else [error, original]


def _retry_after(error: Exception) -> int | None:
    """`Retry-After` in whole seconds, if any source of `error` carries one.

    Only the delta-seconds form: every provider we use sends that, and an
    unparsable value is no reason to turn a wait into a failure.
    """
    for source in _sources(error):
        # any-llm sets `retry_after` on its RateLimitError only.
        value = getattr(source, "retry_after", None)
        if value is None:
            headers = getattr(getattr(source, "response", None), "headers", None)
            value = headers.get("retry-after") if headers is not None else None
        if value is None:
            continue
        try:
            return max(math.ceil(float(value)), 0)
        except (TypeError, ValueError):
            continue
    return None


def _error_detail(error: Exception) -> str:
    """The `detail` of the error's JSON body, as the proxy writes it, else its
    message."""
    for source in _sources(error):
        body = getattr(source, "body", None)
        if isinstance(body, dict) and isinstance(body.get("detail"), str):
            return body["detail"]
    return str(error)


#: What the SDKs raise when a structured reply stopped before it could be
#: parsed: it hit the token ceiling, or a content filter. The OpenAI SDK raises
#: its own from `parse`; any-llm raises its own when it parses the reply itself.
_CUT_SHORT_ERRORS = (
    openai.LengthFinishReasonError,
    openai.ContentFilterFinishReasonError,
    any_llm.LengthFinishReasonError,
    any_llm.ContentFilterFinishReasonError,
)


def cut_short(error: Exception, model: str) -> StructuredOutputError | None:
    """`error` as a `StructuredOutputError`, when it is a structured reply the
    model stopped before it parsed; None for anything else.

    It is a reply that went wrong, not a provider failing. any-llm's unified
    errors file it under `ProviderError`, its catch-all, which reads as an
    outage worth waiting out -- and with a fixed seed the next try is liable
    to run away the same way.
    """
    if not any(isinstance(source, _CUT_SHORT_ERRORS) for source in _sources(error)):
        return None
    return StructuredOutputError(f"{model} returned no parsable output: {error}")


async def _completion(**kwargs: Any) -> ChatCompletion:
    """`acompletion`, with a provider that cannot serve raised as such, and a
    structured reply cut short as `StructuredOutputError`."""
    try:
        # `chat` never streams, so this is never the chunk iterator.
        return cast(ChatCompletion, await acompletion(**kwargs))
    except Exception as error:
        if (unavailable := model_unavailable(error, kwargs["model"])) is not None:
            raise unavailable from error
        if (unparsed := cut_short(error, kwargs["model"])) is not None:
            raise unparsed from error
        raise


@overload
async def chat[T: BaseModel](
    messages: list[Message],
    model: str,
    response_format: type[T],
    temperature: Temperature = 0.7,
    sanitize: bool = True,
    top_logprobs: int | None = None,
    **model_kwargs,
) -> T: ...


@overload
async def chat(
    messages: list[Message],
    model: str,
    temperature: Temperature = 0.7,
    sanitize: bool = True,
    top_logprobs: int | None = None,
    response_format: None = None,
    **model_kwargs,
) -> str: ...


async def chat[T: BaseModel](
    messages: list[Message],
    model: str,
    temperature: Temperature = 0.7,
    sanitize: bool = True,
    top_logprobs: int | None = None,
    response_format: type[T] | None = None,
    **model_kwargs,
) -> str | T:
    provider, model_name = _provider(model)
    request = _merged(
        provider.defaults,
        provider.model_defaults(model_name),
        {
            "temperature": temperature,
            "top_logprobs": top_logprobs,
            "seed": settings.llm.seed,
            "stream": False,
            "response_format": response_format,
            **model_kwargs,
        },
    )
    chat_completion = await _completion(
        messages=provider.prepare(messages),
        **(request | provider.connection(model_name)),
    )

    if response_format:
        reply = chat_completion.choices[0].message
        parsed = getattr(reply, "parsed", None)
        if parsed is None:
            reason = getattr(reply, "refusal", None) or "no parsable output"
            raise StructuredOutputError(
                f"{model} returned no {response_format.__name__}: {reason}"
            )
        return parsed

    choice = chat_completion.choices[0]
    message = (choice.message.content or "").strip()

    if sanitize:
        message = re.sub("^Q:|^Question:", "", message)
        message = re.sub("^A:|^Answer:", "", message)
        message = message.strip().strip('"').strip()

    if not message:
        # The finish reason tells a token ceiling ("length") from a filter.
        reason = getattr(choice.message, "refusal", None) or (
            f"finish reason {getattr(choice, 'finish_reason', None)!r}"
        )
        raise EmptyReplyError(f"{model} returned no text: {reason}")

    return message


# FIXME: This needs a new rewrite
def visual_chat(
    model: str,
    messages: list[Message],
    stream=False,
    session: requests.Session | None = None,
):
    session = session or requests.Session()

    encoded_messages = [
        {
            k: v if k != "images" else [encode_image(image) for image in v]  # ty:ignore[not-iterable]
            for k, v in message.items()
        }
        for message in messages
    ]

    data: dict[str, Any] = {
        "model": model,
        "messages": encoded_messages,
        "stream": stream,
    }

    response = session.post(f"http://{settings.llm.llm_endpoint}/api/chat", json=data)
    response.raise_for_status()

    return response.json()["message"]["content"]
