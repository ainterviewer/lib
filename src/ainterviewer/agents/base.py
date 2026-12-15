import logging
from abc import ABC
from typing import Any, TypeVar, overload

from jinja2 import BaseLoader
from pydantic import BaseModel

from ainterviewer.agents.prompts import BasePrompts, get_agent_prompts
from ainterviewer.logs import content_logger
from ainterviewer.lpm.clients import chat
from ainterviewer.lpm.types import Message
from ainterviewer.types import LanguageCode

T = TypeVar("T", bound=BaseModel)


class BaseAgent[PromptT: "BasePrompts"](ABC):
    messages: list[Message]

    def __init__(
        self,
        model: str,
        language: LanguageCode,
        chat_kwargs: dict[str, Any] | None = None,
        template_loader: BaseLoader | None = None,
        *args,
        **kwargs,
    ):
        # Normalise up front so that `self.language` and the prompts agree, and so
        # that a lowercase code (e.g. straight off a cookie) still resolves.
        language = language.upper()

        self.prompts: PromptT = get_agent_prompts(
            self.__class__.__name__,
            *args,
            lang=language,
            template_loader=template_loader,
            **kwargs,
        )
        self.messages = []
        self.chat_kwargs = chat_kwargs if chat_kwargs else {}
        self.model = model
        self._language = language
        # Prompts and replies carry respondents' answers, so agents log them
        # at debug only, and the library configures no handler: whether
        # they are written anywhere is the application's decision.
        self.logger = logging.getLogger(type(self).__module__)
        # For anything carrying the interview's text; see `content_logger`.
        self.content_logger = content_logger

    @property
    def language(self):
        return self._language

    @overload
    async def chat_api(
        self,
        messages: list[Message],
        response_format: type[T],
        **kwargs,
    ) -> T: ...

    @overload
    async def chat_api(
        self,
        messages: list[Message],
        response_format: None = None,
        **kwargs,
    ) -> str: ...

    async def chat_api(
        self,
        messages: list[Message],
        response_format: type[T] | None = None,
        **kwargs,
    ) -> str | T:
        return await chat(
            messages,
            model=self.model,
            response_format=response_format,
            **self.chat_kwargs,
            **kwargs,
        )
