"""
This module contains the prompt generators for the agents
    in the interview process.
They are not supposed to be imported directly,
    but through the `ainterviewer.agents.prompts.get_prompts` module.
"""

import json
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar, Literal

from jinja2 import BaseLoader, Environment, PackageLoader, StrictUndefined, Template
from pydantic import BaseModel

from ainterviewer.agents.config import ProbingPromptSlots
from ainterviewer.agents.types import DiceStrategy
from ainterviewer.interview_guides import InterviewGuide, Question
from ainterviewer.interview_guides.interview_guide import QuestionSection
from ainterviewer.interview_guides.questions import QuestionBase
from ainterviewer.interview_guides.sections import QuestionSectionTemplate
from ainterviewer.interview_guides.types import ProbeSteering
from ainterviewer.synthesize.interviewees import (
    INTERVIEWEE_INFORMATION_TEMPLATE,
    InterviewSubject,
)
from ainterviewer.types import LanguageCode
from ainterviewer.utils import get_language_dict


def tag(content: object, name: str) -> str:
    """`content` between `<name>` and `</name>`, each on a line of its own: the
    `tag` filter, as in `{{ transcript | tag("transcript") }}`.

    Every prompt sets apart what it injects -- a transcript, a guide, the
    respondent's words -- this way, so that none of it reads as part of the
    instructions. A closing tag of the same name inside the content is broken
    up, so the content cannot end its own block.
    """
    text = str(content).strip().replace(f"</{name}>", f"</ {name}>")
    return f"<{name}>\n{text}\n</{name}>"


def bullets(items: Iterable[object]) -> str:
    """`items` as "- item" lines: the `bullets` filter, as in
    `{{ previous_probes | bullets | tag("previous_probes") }}`."""
    return "\n".join(f"- {item}" for item in items)


def numbered(items: Iterable[Any], form: str = "{}") -> str:
    """`items` as "1. item" lines: the `numbered` filter. `form` puts each item
    in words: "{}" is the item itself, and "({strategy}) {question}" names the
    fields of a mapping."""
    return "\n".join(
        f"{number}. "
        + (form.format(**item) if isinstance(item, Mapping) else form.format(item))
        for number, item in enumerate(items, 1)
    )


class BasePrompts(ABC):
    system_prompt: str = ""

    def __init__(
        self,
        lang: LanguageCode = "EN",
        template_loader: BaseLoader | None = None,
    ):
        if not template_loader:
            template_loader = PackageLoader(
                "ainterviewer.agents.prompts.templates",
                "EN",  # lang
            )

        self.lang: LanguageCode = lang
        # The templates are written in English, so `translation` is the name of the
        # language the agent must actually speak -- `None` when that is English.
        self.translation: str | None = (
            get_language_dict(language_code=lang)["name"] if lang != "EN" else None
        )

        self.env = Environment(loader=template_loader, undefined=StrictUndefined)
        # Jinja's built-in `tojson` escapes `<`, `>`, `&` and `'` for HTML safety, which
        # mangles schema descriptions; these prompts are never HTML, so dump plainly.
        self.env.filters["json"] = lambda value: json.dumps(value, indent=2)
        self.env.filters["tag"] = tag
        self.env.filters["bullets"] = bullets
        self.env.filters["numbered"] = numbered
        self.system_prompt = self.generate_system_prompt()

    def get_template(self, template_name: str) -> Template:
        return self.env.get_template(template_name)

    def get_source(self, template: str | Template) -> str:
        assert self.env.loader

        if isinstance(template, str):
            return self.env.loader.get_source(self.env, template)[0]
        elif isinstance(template, Template):
            if not template.filename:
                raise FileNotFoundError("The template has no filename")

            return self.env.loader.get_source(
                self.env, "/".join(template.filename.split("/")[-2:])
            )[0]

    @abstractmethod
    def generate_system_prompt(self) -> str: ...

    def print_prompt(self):
        if self.system_prompt:
            print("============== SYSTEM PROMPT ==============")
            print(self.system_prompt)
            print("===========================================\n\n")


class AnsweringAgentPrompts(BasePrompts):
    def __init__(self, interview_subject: InterviewSubject | str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.interview_subject: InterviewSubject | str = interview_subject

        self.interviewee_information: str

        if isinstance(interview_subject, InterviewSubject):
            self.interviewee_information = INTERVIEWEE_INFORMATION_TEMPLATE.render(
                interview_subject
            )
        else:
            self.interviewee_information = interview_subject

    def generate_system_prompt(self) -> str:
        system_prompt_template = self.get_template(
            "answering_agent/system_prompt.jinja"
        )
        return system_prompt_template.render(translation=self.translation)

    def generate_answering_prompt(
        self,
        transcript,
        question,
        additional_instructions: str | None = None,
        response_schema: dict | None = None,
    ) -> str:
        answering_prompt_template = self.get_template(
            "answering_agent/instruction_prompt.jinja"
        )

        return answering_prompt_template.render(
            interviewee_information=self.interviewee_information,
            transcript=transcript,
            question=question,
            additional_instructions=additional_instructions,
            translation=self.translation,
            response_schema=response_schema,
        )


class ProbingAgentPrompts(BasePrompts):
    def __init__(
        self,
        *args,
        prompt_slots: ProbingPromptSlots | None = None,
        **kwargs,
    ):
        # Resolve before super().__init__, since BasePrompts.__init__ renders the
        # system prompt (which reads these slots) during construction.
        self.prompt_slots = (prompt_slots or ProbingPromptSlots()).resolved()
        super().__init__(*args, **kwargs)

    def generate_system_prompt(self) -> str:
        return self.get_template("probing_agent/system_prompt.jinja").render(
            persona=self.prompt_slots.persona,
            question_qualities=self.prompt_slots.question_qualities,
            guidelines=self.prompt_slots.guidelines,
        )

    def generate_probing_prompt(
        self,
        interview_framing: str,
        section_description: str,
        question_description: str,
        main_question: str,
        interview_transcript: str,
        suggested_probes: str | None,
        few_shot_examples: list[str] | None = None,
        probe_number: int | None = None,
        max_probes: int | None = None,
        previous_probes: list[str] | None = None,
    ) -> str:
        """Render the general probing prompt. `probe_number` is the 1-based
        index of the probe being generated and `max_probes` the question's
        limit; the budget is only shown when both are given.
        `previous_probes` are the follow-ups already asked for the current
        main question, listed so the agent does not ask them again."""
        return self.get_template("probing_agent/instruction_prompt.jinja").render(
            interview_framing=interview_framing,
            section_description=section_description,
            question_description=question_description,
            main_question=main_question,
            interview_transcript=interview_transcript,
            suggested_probes=suggested_probes,
            translation=self.translation,
            few_shot_examples=few_shot_examples,
            instructions=self.prompt_slots.instructions,
            probe_number=probe_number,
            max_probes=max_probes if probe_number else None,
            previous_probes=previous_probes,
        )

    def generate_suggested_probe_prompt(
        self,
        steering: ProbeSteering,
        interview_framing: str,
        section_description: str,
        question_description: str,
        main_question: str,
        interview_transcript: str,
        suggestions: list[str],
        previous_probes: list[str],
        response_schema: dict,
    ) -> str:
        """Render the prompt that picks one of `suggestions` for the next
        probe: reworded under reword, as written under strict."""
        return self.get_template("probing_agent/suggested_probe_prompt.jinja").render(
            steering=steering,
            interview_framing=interview_framing,
            section_description=section_description,
            question_description=question_description,
            main_question=main_question,
            interview_transcript=interview_transcript,
            suggestions=suggestions,
            previous_probes=previous_probes,
            response_schema=response_schema,
            translation=self.translation,
        )

    STRATEGY_TEMPLATE_MAP: ClassVar[dict[DiceStrategy, str]] = {
        DiceStrategy.DESCRIPTIVE: "probing_agent/descriptive_detail_prompt.jinja",
        DiceStrategy.IDIOGRAPHIC: "probing_agent/idiographic_memory_prompt.jinja",
        DiceStrategy.CLARIFYING: "probing_agent/clarifying_prompt.jinja",
        DiceStrategy.EXPLANATORY: "probing_agent/explanatory_prompt.jinja",
    }

    def generate_specialized_probe_prompt(
        self,
        strategy_name: DiceStrategy,
        interview_framing: str,
        section_description: str,
        question_description: str,
        main_question: str,
        interview_transcript: str,
        suggested_probes: str | None,
        few_shot_examples: list[str] | None = None,
    ) -> str:
        template_name = self.STRATEGY_TEMPLATE_MAP.get(strategy_name)
        if template_name is None:
            raise ValueError(
                f"Unknown probing strategy '{strategy_name}'. "
                f"Available: {list(self.STRATEGY_TEMPLATE_MAP.keys())}"
            )
        return self.get_template(template_name).render(
            interview_framing=interview_framing,
            section_description=section_description,
            question_description=question_description,
            main_question=main_question,
            interview_transcript=interview_transcript,
            suggested_probes=suggested_probes,
            translation=self.translation,
            few_shot_examples=few_shot_examples,
        )

    def generate_master_to_one_prompt(
        self,
        interview_framing: str,
        section_description: str,
        question_description: str,
        main_question: str,
        interview_transcript: str,
        suggested_probes: str | None,
        response_schema: dict,
    ) -> str:
        return self.get_template("probing_agent/master_to_one_prompt.jinja").render(
            interview_framing=interview_framing,
            section_description=section_description,
            question_description=question_description,
            main_question=main_question,
            interview_transcript=interview_transcript,
            suggested_probes=suggested_probes,
            response_schema=response_schema,
        )

    def generate_ensemble_to_master_prompt(
        self,
        interview_framing: str,
        section_description: str,
        question_description: str,
        main_question: str,
        interview_transcript: str,
        suggested_probes: str | None,
        candidate_probes: list[dict[str, str]],
        few_shot_examples: list[str] | None = None,
    ) -> str:
        return self.get_template(
            "probing_agent/ensemble_to_master_prompt.jinja"
        ).render(
            interview_framing=interview_framing,
            section_description=section_description,
            question_description=question_description,
            main_question=main_question,
            interview_transcript=interview_transcript,
            suggested_probes=suggested_probes,
            candidate_probes=candidate_probes,
            translation=self.translation,
            few_shot_examples=few_shot_examples,
        )

    def generate_master_to_ensemble_prompt(
        self,
        interview_framing: str,
        section_description: str,
        question_description: str,
        main_question: str,
        interview_transcript: str,
        suggested_probes: str | None,
        response_schema: dict,
    ) -> str:
        return self.get_template(
            "probing_agent/master_to_ensemble_prompt.jinja"
        ).render(
            interview_framing=interview_framing,
            section_description=section_description,
            question_description=question_description,
            main_question=main_question,
            interview_transcript=interview_transcript,
            suggested_probes=suggested_probes,
            response_schema=response_schema,
        )


class GuideAgentPrompts(BasePrompts):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def generate_system_prompt(self) -> str:
        return self.get_template("guide_agent/system_prompt.jinja").render()

    def generate_question_prompt(
        self,
        interview_transcript: str,
        interview_guide: InterviewGuide,
        section: QuestionSection[Question],
    ) -> str:
        return self.get_template("guide_agent/instruction_prompt.jinja").render(
            interview_guide_component="main question",
            interview_transcript=interview_transcript,
            interview_guide=interview_guide.prompt_json(),
            current_section=section.prompt_json(),
            translation=self.translation,
            interview_guide_component_schema=QuestionBase.model_json_schema(),
        )

    def generate_section_prompt(
        self,
        interview_transcript: str,
        interview_guide: InterviewGuide,
    ) -> str:
        return self.get_template("guide_agent/instruction_prompt.jinja").render(
            interview_guide_component="question section",
            interview_transcript=interview_transcript,
            interview_guide=interview_guide.prompt_json(),
            # A whole section is being generated, so there is no current one. The
            # template is shared with `generate_question_prompt` and renders under
            # StrictUndefined, so this must be passed explicitly.
            current_section=None,
            translation=self.translation,
            interview_guide_component_schema=QuestionSectionTemplate.model_json_schema(),
        )

    def generate_from_instructions_prompt(
        self,
        component: Literal["interview guide", "question section", "main question"],
        instructions: str,
        schema: type[BaseModel],
        interview_guide: InterviewGuide | None = None,
        section: QuestionSection[Question] | None = None,
    ) -> str:
        """The prompt for a guide part written to a researcher's instructions,
        before any interview: the dashboard's generators and its assistant."""
        return self.get_template("guide_agent/generate_prompt.jinja").render(
            interview_guide_component=component,
            instructions=instructions,
            interview_guide=interview_guide.prompt_json() if interview_guide else None,
            current_section=section.prompt_json() if section else None,
            translation=self.translation,
            interview_guide_component_schema=schema.model_json_schema(),
        )


class HistoryAgentPrompts(BasePrompts):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def generate_system_prompt(self) -> str:
        return self.get_template("history_agent/system_prompt.jinja").render()


class SecurityAgentPrompts(BasePrompts):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def generate_system_prompt(self) -> str:
        return self.get_template("security_agent/system_prompt.jinja").render()

    def generate_security_prompt(
        self,
        interview_framing: str,
        section_description: str,
        question_description: str,
        transcript: str,
        assessment_questions: str,
        assessment_example: str,
    ) -> str:
        return self.get_template("security_agent/instruction_prompt.jinja").render(
            interview_framing=interview_framing,
            section_description=section_description,
            question_description=question_description,
            interview_transcript=transcript,
            assessment_questions=assessment_questions,
            assessment_example=assessment_example,
        )


class ClassificationAgentPrompts(BasePrompts):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def generate_system_prompt(self) -> str:
        return self.get_template("classification_agent/system_prompt.jinja").render()

    def generate_classification_prompt(
        self,
        text: str,
        next_question_instruction: str,
        interview_history: str | None = None,
        classification_examples: str | dict | None = None,
    ) -> str:
        return self.get_template(
            "classification_agent/instruction_prompt.jinja"
        ).render(
            text=text,
            next_question_instruction=next_question_instruction,
            classification_examples=classification_examples,
            interview_history=interview_history,
        )

    def generate_answered_suggestions_prompt(
        self,
        transcript: str,
        main_question: str,
        suggestions: list[str],
    ) -> str:
        return self.get_template(
            "classification_agent/answered_suggestions_prompt.jinja"
        ).render(
            transcript=transcript,
            main_question=main_question,
            suggestions=suggestions,
        )

    def generate_refusal_prompt(
        self,
        main_question: str,
        turn: str,
    ) -> str:
        return self.get_template("classification_agent/refusal_prompt.jinja").render(
            main_question=main_question,
            turn=turn,
        )

    def generate_exhausted_prompt(
        self,
        section_description: str,
        question_description: str,
        main_question: str,
        transcript: str,
    ) -> str:
        return self.get_template("classification_agent/exhausted_prompt.jinja").render(
            section_description=section_description,
            question_description=question_description,
            main_question=main_question,
            transcript=transcript,
        )

    def generate_answered_question_prompt(
        self,
        question: str,
        transcript: str,
    ) -> str:
        return self.get_template(
            "classification_agent/answered_question_prompt.jinja"
        ).render(
            question=question,
            transcript=transcript,
        )


class ReformulationAgentPrompts(BasePrompts):
    def generate_system_prompt(self) -> str:
        return self.get_template("reformulation_agent/system_prompt.jinja").render()

    def generate_reformulation_prompt(
        self,
        transcript: str,
        section_description: str,
        question_description: str,
        question: str,
        reason: str,
        new_section: bool = False,
    ) -> str:
        return self.get_template("reformulation_agent/instruction_prompt.jinja").render(
            transcript=transcript,
            section_description=section_description,
            question_description=question_description,
            question=question,
            reason=reason,
            new_section=new_section,
            translation=self.translation,
        )


class VisualAgentPrompts(BasePrompts):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.description_prompt = self.generate_description_prompt()

    def generate_system_prompt(self) -> str:
        return self.get_template("visual_agent/system_prompt.jinja").render()

    def generate_description_prompt(self) -> str:
        return self.get_template("visual_agent/instruction_prompt.jinja").render()
