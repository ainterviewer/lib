from typing import Literal

from ainterviewer.agents.base import BaseAgent
from ainterviewer.agents.prompts.agent_prompts import ReformulationAgentPrompts
from ainterviewer.lpm.types import Message
from ainterviewer.types import LanguageCode, MessageRole
from ainterviewer.utils import strip_leading_filler

#: Why a guide's main question is put differently: to follow on from the
#: conversation, or because the respondent has already answered it.
ReformulationReason = Literal["already_answered", "segue"]


class ReformulationAgent(BaseAgent[ReformulationAgentPrompts]):
    def __init__(
        self,
        language: LanguageCode,
        *args,
        **kwargs,
    ):
        """An agent that adapts how a guide's main question is put to the
        conversation so far, without changing what it asks."""
        super().__init__(*args, language=language, **kwargs)  # ty:ignore[parameter-already-assigned]

        self.messages = [
            {"role": MessageRole.SYSTEM, "content": self.prompts.system_prompt},
        ]

    async def reformulate_question(
        self,
        transcript: str,
        section_description: str,
        question_description: str,
        question: str,
        reason: ReformulationReason,
        new_section: bool = False,
    ) -> str:
        """`question` put to the respondent after `transcript`: bridged from
        the conversation (`segue`), or built on what they already said about
        it (`already_answered`). `new_section` says the question opens its
        section."""
        reformulation_prompt = self.prompts.generate_reformulation_prompt(
            transcript=transcript,
            section_description=section_description,
            question_description=question_description,
            question=question,
            reason=reason,
            new_section=new_section,
        )

        messages: list[Message] = self.messages + [
            {"role": MessageRole.USER, "content": reformulation_prompt}
        ]

        self.content_logger.debug("Reformulating question: %s", reformulation_prompt)

        reformulated_question = strip_leading_filler(
            await self.chat_api(messages), self._language
        )

        self.content_logger.debug("Reformulated question: %s", reformulated_question)

        return reformulated_question
