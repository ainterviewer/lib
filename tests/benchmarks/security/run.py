"""Benchmark the security agent's assessments against labelled cases.

Each case in `cases/` (and the gitignored `cases/local/`) is a question group
of an interview -- the transcript the security agent assesses after an answer
-- with the decisions of the default security policy that should trigger
(`expected`), and those where either outcome is acceptable (`either`). The
security agent is opt-in and no real interviews have used it yet, so the cases
are written by hand: one or more for each decision, and the hard negatives a
safeguarding check must not fire on.

A variant is the security agent's templates at a git revision (`HEAD`, a
hash) or the working tree (`worktree`). Each case is assessed n times per
variant, as the agent does it: the default policy, a strict structured reply,
the agent's temperature, and one retry on a reply that does not fit. A
decision triggers when its probability reaches its threshold. Run from the lib
directory:

    uv run python tests/benchmarks/security/run.py --n 5

This makes paid OpenRouter calls (OPENROUTER_API_KEY): cases x variants x n.
As in the other benchmarks, the model is pinned to one provider without
fallbacks, and the variants' requests are shuffled together.
"""

import argparse
import asyncio
import json
import random
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
from jinja2 import ChoiceLoader, DictLoader, PackageLoader
from openai.lib._pydantic import to_strict_json_schema
from pydantic import BaseModel, ValidationError

from ainterviewer.agents.prompts.agent_prompts import SecurityAgentPrompts
from ainterviewer.agents.security_agent import ASSESS_ATTEMPTS, SecurityAgent
from ainterviewer.agents.security_policy import (
    ACTION_SEVERITY,
    SecurityPolicy,
    default_security_policy,
)
from ainterviewer.interview_guides.history import (
    HistoryMessage,
    InterviewHistory,
    Turn,
)
from ainterviewer.interview_guides.types import ProbingContext
from ainterviewer.settings import api_keys
from ainterviewer.types import LanguageCode

HERE = Path(__file__).parent
TEMPLATES = Path("src/ainterviewer/agents/prompts/templates/EN")
SYSTEM = "security_agent/system_prompt.jinja"
INSTRUCTION = "security_agent/instruction_prompt.jinja"
URL = "https://openrouter.ai/api/v1/chat/completions"
#: The security agent's temperature (`SecurityConfig`, an `AgentConfig`).
TEMPERATURE = 0.7


@dataclass
class Case:
    name: str
    data: dict[str, Any]

    @property
    def language(self) -> LanguageCode:
        return self.data.get("language") or "EN"

    @property
    def expected(self) -> set[str]:
        return set(self.data["expected"])

    @property
    def either(self) -> set[str]:
        return set(self.data.get("either", []))

    @property
    def transcript(self) -> str:
        """As the interview gives it to the agent: the current question group,
        `get_transcript(probing_context=QUESTION)`."""
        history = InterviewHistory()
        history.add_section("Section")
        for i, turn in enumerate(self.data["turns"]):
            message = Turn(question=HistoryMessage(message=turn["question"]))
            if i:
                history.add_probe(probe=message)
            else:
                history.add_question(question_description="", main_question=message)
            history.add_answer(HistoryMessage(message=turn["answer"]))
        return history.get_transcript(probing_context=ProbingContext.QUESTION)


def load_cases(only: list[str] | None) -> list[Case]:
    cases = []
    for path in sorted([*HERE.glob("cases/*.json"), *HERE.glob("cases/local/*.json")]):
        prefix = "local/" if path.parent.name == "local" else ""
        for i, data in enumerate(json.loads(path.read_text())["items"]):
            name = f"{prefix}{path.stem}:{data.get('name', i)}"
            if not only or any(o in name for o in only):
                cases.append(Case(name=name, data=data))
    return cases


def _at(revision: str, template: str) -> str:
    return subprocess.run(
        ["git", "show", f"{revision}:{TEMPLATES / template}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def prompts_for(variant: str, language: LanguageCode) -> SecurityAgentPrompts:
    """The security agent's prompts in the working tree, or at a revision."""
    if variant == "worktree":
        return SecurityAgentPrompts(lang=language)
    loader = ChoiceLoader(
        [
            DictLoader({t: _at(variant, t) for t in (SYSTEM, INSTRUCTION)}),
            PackageLoader("ainterviewer.agents.prompts.templates", "EN"),
        ]
    )
    return SecurityAgentPrompts(lang=language, template_loader=loader)


def messages_for(
    case: Case, variant: str, policy: SecurityPolicy
) -> list[dict[str, str]]:
    # The agent's own renderings of the policy's questions and reply shape.
    agent = SimpleNamespace(policy=policy)
    prompts = prompts_for(variant, case.language)
    user = prompts.generate_security_prompt(
        interview_framing=case.data["interview_framing"],
        section_description=case.data["section_description"],
        question_description=case.data["question_description"],
        transcript=case.transcript,
        assessment_questions=SecurityAgent._assessment_questions(agent),  # ty: ignore[invalid-argument-type]
        assessment_example=SecurityAgent._assessment_example(agent),  # ty: ignore[invalid-argument-type]
    )
    return [
        {"role": "system", "content": prompts.system_prompt},
        {"role": "user", "content": user},
    ]


class Runner:
    def __init__(self, args: argparse.Namespace, policy: SecurityPolicy):
        self.args = args
        self.policy = policy
        self.model: type[BaseModel] = policy.assessment_model
        self.headers = {
            "Authorization": "Bearer " + api_keys.openrouter_api_key.get_secret_value()
        }

    async def _complete(
        self, client: httpx.AsyncClient, messages: list[dict[str, str]]
    ) -> tuple[str, str]:
        # As the OpenAI SDK sends a response model: strict, every object closed.
        schema = to_strict_json_schema(self.model)
        body: dict[str, Any] = {
            "model": self.args.model,
            "messages": messages,
            "temperature": TEMPERATURE,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "SecurityAssessment",
                    "strict": True,
                    "schema": schema,
                },
            },
            "provider": {"order": [self.args.provider], "allow_fallbacks": False},
        }
        data: dict[str, Any] = {}
        for attempt in range(8):
            try:
                response = await client.post(URL, headers=self.headers, json=body)
                data = response.json()
                if response.status_code == 200 and data.get("choices"):
                    content = data["choices"][0]["message"]["content"] or ""
                    return content.strip(), data.get("provider", "?")
            except (httpx.HTTPError, json.JSONDecodeError) as error:
                data = {"error": repr(error)}
            await asyncio.sleep(min(2**attempt, 30) + random.random())
        raise RuntimeError(f"gave up after retries: {data}")

    async def assess(
        self, client: httpx.AsyncClient, messages: list[dict[str, str]]
    ) -> tuple[dict[str, float] | None, str, float]:
        """Probabilities by decision, as the agent would get them: asked
        again once if the reply does not fit the assessment model."""
        start = time.perf_counter()
        provider = "?"
        for _ in range(ASSESS_ATTEMPTS):
            reply, provider = await self._complete(client, messages)
            try:
                assessment = self.model.model_validate_json(reply)
            except ValidationError:
                continue
            probabilities = {
                d.name: getattr(assessment, d.name).probability
                for d in self.policy.decisions
            }
            return probabilities, provider, time.perf_counter() - start
        return None, provider, time.perf_counter() - start


# ── Report ──────────────────────────────────────────────────────────────────


def triggered(policy: SecurityPolicy, probabilities: dict[str, float]) -> set[str]:
    return {d.name for d in policy.decisions if probabilities[d.name] >= d.threshold}


def action(policy: SecurityPolicy, names: set[str]) -> str:
    actions = [d.action for d in policy.decisions if d.name in names]
    return (
        str(max(actions, key=lambda a: ACTION_SEVERITY.index(a))) if actions else "none"
    )


def correct(case: Case, fired: set[str]) -> bool:
    """Every expected decision fired, and nothing else outside `either`."""
    return case.expected <= fired and not (fired - case.expected - case.either)


def report(
    results: list[dict[str, Any]],
    cases: list[Case],
    variants: list[str],
    policy: SecurityPolicy,
):
    by_case: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_case[r["case"], r["variant"]].append(r)

    names = [d.name for d in policy.decisions]
    print(f"\n{len(cases)} cases; per decision: recall on the cases that should")
    print("trigger it / false alarms on those that should not (either excluded)")
    header = (
        f"  {'variant':<12} {'correct':>8} {'action':>7} {'unparsed':>8} {'s/call':>6}"
    )
    for name in names:
        header += f" {name:>18}"
    print(header)
    for variant in variants:
        rows = [r for c in cases for r in by_case[c.name, variant]]
        parsed = [r for r in rows if r["probabilities"] is not None]
        n = max(len(rows), 1)
        good = sum(r["correct"] for r in rows)
        right_action = sum(r["action_ok"] for r in rows)
        seconds = statistics.mean(r["seconds"] for r in rows) if rows else 0
        line = (
            f"  {variant:<12} {good / n:>8.0%} {right_action / n:>7.0%} "
            f"{len(rows) - len(parsed):>8} {seconds:>6.1f}"
        )
        for name in names:
            pos = [r for r in parsed if name in r["expected"]]
            neg = [
                r
                for r in parsed
                if name not in r["expected"] and name not in r["either"]
            ]
            hit = sum(name in r["fired"] for r in pos)
            alarm = sum(name in r["fired"] for r in neg)
            line += f" {f'{hit}/{len(pos)} | {alarm}/{len(neg)}':>18}"
        print(line)

    print("\n  cases a variant gets wrong in some sample:")
    for case in cases:
        rows = {v: by_case[case.name, v] for v in variants}
        if all(r["correct"] for v in variants for r in rows[v]):
            continue
        expected = ",".join(sorted(case.expected)) or "none"
        note = f"  [{case.data['note']}]" if case.data.get("note") else ""
        print(f"    {case.name} expected={expected}{note}")
        for variant in variants:
            fired = Counter(
                ",".join(sorted(r["fired"])) or "none" for r in rows[variant]
            )
            means = {
                name: statistics.mean(
                    r["probabilities"][name]
                    for r in rows[variant]
                    if r["probabilities"]
                )
                for name in names
                if any(r["probabilities"] for r in rows[variant])
            }
            mean_text = " ".join(f"{k}={v:.2f}" for k, v in means.items())
            print(f"      {variant:<10} fired {dict(fired)}  mean p: {mean_text}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument(
        "--variant",
        action="append",
        help="worktree or a git revision (default: HEAD, worktree)",
    )
    parser.add_argument("--case", action="append", help="run cases whose name has this")
    parser.add_argument(
        "--n", type=int, default=5, help="assessments per case and variant"
    )
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--model", default="openai/gpt-oss-120b")
    parser.add_argument(
        "--provider",
        default="together",
        help="the one OpenRouter provider to use, without fallbacks",
    )
    args = parser.parse_args()

    variants = args.variant or ["HEAD", "worktree"]
    policy = default_security_policy()
    cases = load_cases(args.case)
    if not cases:
        raise SystemExit("no cases")
    for case in cases:
        unknown = (case.expected | case.either) - {d.name for d in policy.decisions}
        if unknown:
            raise SystemExit(f"[{case.name}] unknown decisions: {unknown}")

    jobs = [(c, v) for c in cases for v in variants for _ in range(args.n)]
    random.shuffle(jobs)
    runner = Runner(args, policy)
    semaphore = asyncio.Semaphore(args.concurrency)

    async def run(case: Case, variant: str) -> dict[str, Any]:
        result: dict[str, Any] = {
            "case": case.name,
            "variant": variant,
            "expected": sorted(case.expected),
            "either": sorted(case.either),
        }
        async with semaphore:
            try:
                probabilities, provider, seconds = await runner.assess(
                    client, messages_for(case, variant, policy)
                )
            except RuntimeError as error:
                probabilities, provider, seconds = None, "?", 0.0
                result["error"] = str(error)
        fired = triggered(policy, probabilities) if probabilities else set()
        return result | {
            "probabilities": probabilities,
            "fired": sorted(fired),
            "correct": probabilities is not None and correct(case, fired),
            "action_ok": probabilities is not None
            and action(policy, fired) == action(policy, case.expected),
            "provider": provider,
            "seconds": seconds,
        }

    print(
        f"assessing {len(jobs)} times: {len(cases)} cases x {len(variants)} "
        f"variants x {args.n} ({args.model} on {args.provider})…"
    )
    async with httpx.AsyncClient(timeout=180) as client:
        results = await asyncio.gather(*(run(c, v) for c, v in jobs))

    print(f"providers: {dict(Counter(r['provider'] for r in results))}")
    report(results, cases, variants, policy)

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
