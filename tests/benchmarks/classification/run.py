"""Benchmark the classification agent's checks against labelled cases.

Each file in `cases/` (and the gitignored `cases/local/`) holds labelled items
for one check, named in its `task`:

- refusal: the latest exchange under a main question. Does the answer decline
  it or ask to move on, so that probing should stop?
- exhausted: a question's turns so far. Would another probe add little?
- answered: the interview before a main question. Has the respondent already
  answered it?

A variant is how the check is put to the model:

- `generic`: the generic criterion prompt (`instruction_prompt.jinja`), called
  the way the interview called it before each check had a prompt of its own;
- `dedicated`: the check's own template in the working tree;
  `generic@REV` and `dedicated@REV` read the templates at a git revision
  instead.

Transcripts are rendered with the interview's own history classes, so they
read as they do in production. Run from the lib directory:

    uv run python tests/benchmarks/classification/run.py --n 3

This makes paid OpenRouter calls (OPENROUTER_API_KEY): items x variants x n.
As in the probing benchmark, the model is pinned to one provider without
fallbacks, and every variant's requests are shuffled together. At temperature
0 the answers still vary a little between calls; an item whose answers differ
is reported as unstable.

With `--provider self-hosted` the model under test is instead the interview's
own, behind the EC2 proxy (VLLM_API_KEY, `vllm_base_url`), asked with the token
ceiling and reasoning effort production gives it. The proxy starts another GPU
instance once a pool passes its per-instance connection limit (5), and the fleet
may be serving interviews: keep `--concurrency` below it.
"""

import argparse
import asyncio
import json
import random
import re
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from jinja2 import ChoiceLoader, DictLoader, PackageLoader
from pydantic import BaseModel

from ainterviewer.agents.classification_agent import (
    AnsweredQuestionModel,
    BinaryClassificationModel,
    ExhaustedModel,
    RefusalModel,
)
from ainterviewer.agents.prompts.agent_prompts import ClassificationAgentPrompts
from ainterviewer.interview_guides.history import (
    HistoryMessage,
    InterviewHistory,
    Turn,
)
from ainterviewer.settings import api_keys, settings

HERE = Path(__file__).parent
TEMPLATES = Path("src/ainterviewer/agents/prompts/templates/EN")
URL = "https://openrouter.ai/api/v1/chat/completions"
#: `--provider` for the interview's own self-hosted model, reached where
#: `lpm.clients` sends a model without a provider prefix (the EC2 proxy).
SELF_HOSTED = "self-hosted"
GENERIC_TEMPLATE = "classification_agent/instruction_prompt.jinja"

#: The criteria the interview gave the generic prompt, before each check had
#: a prompt of its own.
GENERIC_CRITERIA = {
    "refusal": "The respondent explicitly refuses to answer the question or "
    "expresses a wish to skip to the next question",
    "exhausted": "The main question has been extensively and satisfactorily "
    "answered by the user",
    "answered": "The question has already been answered by the user in the interview",
}


@dataclass(frozen=True)
class Check:
    template: str
    #: The structured reply asked for.
    response: type[BaseModel]
    #: The reply's field holding the decision, and the item's label.
    field: str


CHECKS = {
    "refusal": Check(
        "classification_agent/refusal_prompt.jinja", RefusalModel, "refused"
    ),
    "exhausted": Check(
        "classification_agent/exhausted_prompt.jinja", ExhaustedModel, "exhausted"
    ),
    "answered": Check(
        "classification_agent/answered_question_prompt.jinja",
        AnsweredQuestionModel,
        "answered",
    ),
}


@dataclass
class Item:
    task: str
    name: str
    data: dict[str, Any]

    @property
    def label(self) -> bool:
        return self.data[CHECKS[self.task].field]

    @property
    def summary(self) -> str:
        """One line to recognise the item by in the report."""
        match self.task:
            case "refusal":
                text = f"{self.data['question']} -> {self.data['answer']}"
            case "exhausted":
                text = f"{self.data['main_question']} ({len(self.data['turns'])} turns)"
            case _:
                text = self.data["question"]
        return text.replace("\n", " ")[:110]


def load_items(only: list[str] | None) -> list[Item]:
    items = []
    for path in sorted([*HERE.glob("cases/*.json"), *HERE.glob("cases/local/*.json")]):
        content = json.loads(path.read_text())
        task = content["task"]
        if only and task not in only:
            continue
        prefix = "local/" if path.parent.name == "local" else ""
        for i, data in enumerate(content["items"]):
            name = f"{prefix}{path.stem}:{data.get('name', i)}"
            items.append(Item(task=task, name=name, data=data))
    return items


# ── Transcripts, as the interview renders them ──────────────────────────────


def _history(turns: list[dict[str, Any]]) -> InterviewHistory:
    """An interview of `turns`: each a main question, or a probe of the main
    question before it when marked `probe`."""
    history = InterviewHistory()
    history.add_section("Section")
    for turn in turns:
        message = Turn(question=HistoryMessage(message=turn["question"]))
        if turn.get("probe"):
            history.add_probe(probe=message)
        else:
            history.add_question(question_description="", main_question=message)
        if turn.get("answer") is not None:
            history.add_answer(HistoryMessage(message=turn["answer"]))
    return history


def refusal_turn(data: dict[str, Any]) -> str:
    return Turn(
        question=HistoryMessage(message=data["question"]),
        answer=HistoryMessage(message=data["answer"]),
    ).transcribe()


def question_transcript(data: dict[str, Any]) -> str:
    """The question's own turns, the first being the main question."""
    turns = [dict(turn, probe=i > 0) for i, turn in enumerate(data["turns"])]
    return _history(turns).current_question.transcribe()


def interview_transcript(data: dict[str, Any]) -> str:
    return _history(data["turns"]).get_transcript(with_excludes=True)


# ── Prompts ─────────────────────────────────────────────────────────────────


def prompts_for(variant: str) -> ClassificationAgentPrompts:
    """The prompts as of `variant`: with `@REV`, the classification agent's
    templates at that revision, otherwise the working tree's."""
    if "@" not in variant:
        return ClassificationAgentPrompts()
    revision = variant.partition("@")[2]
    names = [
        "classification_agent/system_prompt.jinja",
        GENERIC_TEMPLATE,
        *(check.template for check in CHECKS.values()),
    ]
    templates = {
        name: subprocess.run(
            ["git", "show", f"{revision}:{TEMPLATES / name}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for name in names
    }
    loader = ChoiceLoader(
        [
            DictLoader(templates),
            PackageLoader("ainterviewer.agents.prompts.templates", "EN"),
        ]
    )
    return ClassificationAgentPrompts(template_loader=loader)


def render(
    item: Item, variant: str, prompts: ClassificationAgentPrompts
) -> tuple[str, type[BaseModel], str]:
    """The user message, the reply asked for, and the field to read."""
    data = item.data
    if variant.partition("@")[0] == "generic":
        match item.task:
            case "refusal":
                text = refusal_turn(data)
                context = "Main question: " + data["main_question"]
            case "exhausted":
                text = json.dumps(
                    {
                        "section_description": data["section_description"],
                        "question_description": data["question_description"],
                        "main_question": data["main_question"],
                    }
                )
                # The question's transcript, with its description in front.
                context = question_transcript(data)
                if data["question_description"]:
                    context = data["question_description"] + "\n\n" + context
            case _:
                text = data["question"]
                context = interview_transcript(data)
        message = prompts.generate_classification_prompt(
            text, GENERIC_CRITERIA[item.task], context
        )
        return message, BinaryClassificationModel, "classification"

    check = CHECKS[item.task]
    match item.task:
        case "refusal":
            message = prompts.generate_refusal_prompt(
                data["main_question"], refusal_turn(data)
            )
        case "exhausted":
            message = prompts.generate_exhausted_prompt(
                data["section_description"],
                data["question_description"],
                data["main_question"],
                question_transcript(data),
            )
        case _:
            message = prompts.generate_answered_question_prompt(
                data["question"], interview_transcript(data)
            )
    return message, check.response, check.field


def parse(reply: str, field: str) -> bool | None:
    try:
        value = json.loads(reply).get(field)
        if isinstance(value, bool):
            return value
    except (json.JSONDecodeError, AttributeError):
        pass
    match = re.search(r"\b(true|false)\b", reply.lower())
    return match.group(1) == "true" if match else None


# ── Calls ───────────────────────────────────────────────────────────────────


class Runner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.self_hosted = args.provider == SELF_HOSTED
        if self.self_hosted:
            self.url = settings.llm.vllm_api_base + "/chat/completions"
            key = api_keys.vllm_api_key
        else:
            self.url = URL
            key = api_keys.openrouter_api_key
        self.headers = {"Authorization": "Bearer " + key.get_secret_value()}

    def route(self, body: dict[str, Any]) -> None:
        """Send `body` where `--provider` says, with the request arguments
        the interview's client gives that provider."""
        if self.self_hosted:
            # As `lpm.clients` sends a self-hosted model: a token ceiling, and
            # the reasoning effort the settings give it.
            if settings.llm.vllm_max_tokens is not None:
                body["max_tokens"] = settings.llm.vllm_max_tokens
            effort = self.args.effort or settings.llm.vllm_reasoning_effort
            if effort:
                body["reasoning_effort"] = effort
            return
        body["provider"] = {"order": [self.args.provider], "allow_fallbacks": False}
        if self.args.effort:
            body["reasoning"] = {"effort": self.args.effort}

    async def ask(
        self,
        client: httpx.AsyncClient,
        system: str,
        message: str,
        response: type[BaseModel],
    ) -> tuple[str, str, float]:
        schema = response.model_json_schema() | {"additionalProperties": False}
        body: dict[str, Any] = {
            "model": self.args.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": message},
            ],
            # The classification agent's temperature. On OpenRouter the
            # interview's client also asks for reasoning effort "low"; pass
            # `--effort low` to match it.
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": response.__name__,
                    "strict": True,
                    "schema": schema,
                },
            },
        }
        self.route(body)

        data: dict[str, Any] = {}
        for attempt in range(8):
            start = time.perf_counter()
            try:
                reply = await client.post(self.url, headers=self.headers, json=body)
                data = reply.json()
                if reply.status_code == 200 and data.get("choices"):
                    content = data["choices"][0]["message"]["content"] or ""
                    elapsed = time.perf_counter() - start
                    provider = SELF_HOSTED if self.self_hosted else data.get("provider")
                    return content.strip(), provider or "?", elapsed
            except (httpx.HTTPError, json.JSONDecodeError) as error:
                data = {"error": repr(error)}
            await asyncio.sleep(min(2**attempt, 30) + random.random())
        raise RuntimeError(f"gave up after retries: {data}")


# ── Report ──────────────────────────────────────────────────────────────────


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for the proportion k/n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return centre - half, centre + half


def report(results: list[dict[str, Any]], items: list[Item], variants: list[str]):
    by_item: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        by_item[result["item"], result["variant"]].append(result)

    tasks = sorted({item.task for item in items})
    for task in tasks:
        task_items = [item for item in items if item.task == task]
        positives = sum(item.label for item in task_items)
        print(
            f"\n{task}: {len(task_items)} items "
            f"({positives} positive, {len(task_items) - positives} negative)"
        )
        print(
            f"  {'variant':<24} {'accuracy':>9} {'95% CI':>13} "
            f"{'FP':>4} {'FN':>4} {'unparsed':>8} {'unstable':>8} {'s/call':>7}"
        )
        for variant in variants:
            rows = [r for item in task_items for r in by_item[item.name, variant]]
            judged = [r for r in rows if r["decision"] is not None]
            right = sum(r["decision"] == r["label"] for r in judged)
            fp = sum(r["decision"] and not r["label"] for r in judged)
            fn = sum(not r["decision"] and r["label"] for r in judged)
            unstable = sum(
                len({r["decision"] for r in by_item[item.name, variant]}) > 1
                for item in task_items
            )
            low, high = wilson(right, len(rows))
            seconds = sum(r["seconds"] for r in rows) / max(len(rows), 1)
            print(
                f"  {variant:<24} {right / max(len(rows), 1):>9.0%} "
                f"{f'{low:.0%}-{high:.0%}':>13} {fp:>4} {fn:>4} "
                f"{len(rows) - len(judged):>8} {unstable:>8} {seconds:>7.1f}"
            )

        print("  items any variant gets wrong (majority):")
        for item in task_items:
            majorities = {}
            for variant in variants:
                decisions = Counter(r["decision"] for r in by_item[item.name, variant])
                majorities[variant] = decisions.most_common(1)[0][0]
            if all(m == item.label for m in majorities.values()):
                continue
            marks = " ".join(
                f"{v}={'?' if m is None else 'T' if m else 'F'}"
                for v, m in majorities.items()
            )
            note = f"  [{item.data['note']}]" if item.data.get("note") else ""
            print(
                f"    {item.name} label={'T' if item.label else 'F'} {marks}: "
                f"{item.summary}{note}"
            )


async def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument(
        "--variant",
        action="append",
        help="generic, dedicated, or either @REV (default: generic, dedicated)",
    )
    parser.add_argument(
        "--task", action="append", choices=list(CHECKS), help="(default: all)"
    )
    parser.add_argument("--n", type=int, default=3, help="calls per item and variant")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--model", default="openai/gpt-oss-120b")
    parser.add_argument(
        "--provider",
        default="together",
        help="the one OpenRouter provider to use, without fallbacks, or "
        f"'{SELF_HOSTED}' for the interview's own model behind the EC2 proxy",
    )
    parser.add_argument(
        "--effort",
        help="reasoning effort (default: none on OpenRouter; the settings' "
        "vllm_reasoning_effort when self-hosted, as in production)",
    )
    args = parser.parse_args()

    variants = args.variant or ["generic", "dedicated"]
    for variant in variants:
        if variant.partition("@")[0] not in ("generic", "dedicated"):
            raise SystemExit(f"unknown variant {variant!r}")

    items = load_items(args.task)
    if not items:
        raise SystemExit("no cases")
    prompts = {variant: prompts_for(variant) for variant in variants}

    jobs = [(item, v) for item in items for v in variants for _ in range(args.n)]
    random.shuffle(jobs)

    runner = Runner(args)
    semaphore = asyncio.Semaphore(args.concurrency)

    async def run(item: Item, variant: str) -> dict[str, Any]:
        message, response, field = render(item, variant, prompts[variant])
        result: dict[str, Any] = {
            "item": item.name,
            "task": item.task,
            "variant": variant,
            "label": item.label,
        }
        async with semaphore:
            try:
                reply, provider, seconds = await runner.ask(
                    client, prompts[variant].system_prompt, message, response
                )
            except RuntimeError as error:
                return result | {"decision": None, "error": str(error), "seconds": 0}
        return result | {
            "decision": parse(reply, field),
            "reply": reply,
            "provider": provider,
            "seconds": seconds,
        }

    print(
        f"asking {len(jobs)} times: {len(items)} items x {len(variants)} variants "
        f"x {args.n} ({args.model} on {args.provider})…"
    )
    async with httpx.AsyncClient(timeout=180) as client:
        results = await asyncio.gather(*(run(item, v) for item, v in jobs))

    print(f"providers: {dict(Counter(r.get('provider') for r in results))}")
    report(results, items, variants)

    out = HERE / "results" / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps(
            {"args": vars(args), "variants": variants, "results": results},
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    asyncio.run(main())
