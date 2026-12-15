from ainterviewer.agents.base import BaseAgent
from ainterviewer.agents.prompts.agent_prompts import GuideAgentPrompts
from ainterviewer.interview_guides import InterviewGuide, Question
from ainterviewer.interview_guides.interview_guide import QuestionSection
from ainterviewer.interview_guides.questions import QuestionBase
from ainterviewer.interview_guides.sections import QuestionSectionTemplate
from ainterviewer.lpm.types import Message
from ainterviewer.types import LanguageCode, MessageRole


class GuideAgent(BaseAgent[GuideAgentPrompts]):
    def __init__(
        self,
        language: LanguageCode,
        *args,
        **kwargs,
    ):
        """An agent that probes an interviewee based on an interview an interview guide and the answers."""
        super().__init__(*args, language=language, **kwargs)  # ty:ignore[parameter-already-assigned]

        self.messages: list[Message] = [
            {"role": MessageRole.SYSTEM, "content": self.prompts.system_prompt},
        ]

    async def generate_main_question(
        self,
        interview_transcript: str,
        interview_guide: InterviewGuide,
        section: QuestionSection[Question],
        max_probes_n: int | None = None,
        max_probes_time: int | None = None,
    ) -> Question:
        probing_prompt = self.prompts.generate_question_prompt(
            interview_transcript=interview_transcript,
            interview_guide=interview_guide,
            section=section,
        )

        messages: list[Message] = self.messages + [
            {"role": MessageRole.USER, "content": probing_prompt}
        ]
        self.content_logger.debug("Generating main question: %s", messages)
        base = await self.chat_api(messages, response_format=QuestionBase)
        self.content_logger.debug("Main question generated: %s", base)

        question = Question.model_validate(base.model_dump())

        if max_probes_n is not None:
            question.max_probes_n = max_probes_n

        if max_probes_time is not None:
            question.max_probes_time = max_probes_time

        return question

    async def generate_question_section(
        self,
        interview_transcript: str,
        interview_guide: InterviewGuide,
    ) -> QuestionSection[Question]:
        probing_prompt = self.prompts.generate_section_prompt(
            interview_transcript=interview_transcript,
            interview_guide=interview_guide,
        )

        messages: list[Message] = self.messages + [
            {"role": MessageRole.USER, "content": probing_prompt}
        ]
        self.content_logger.debug("Generating main question: %s", messages)
        template = await self.chat_api(
            messages, response_format=QuestionSectionTemplate
        )
        self.content_logger.debug("Main question generated: %s", template)

        question_section = QuestionSection[Question].model_validate(
            template.model_dump()
        )

        return question_section
