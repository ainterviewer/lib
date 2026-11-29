"""Benchmark how the reformulation agent puts a guide's main question to the
respondent.

Each case in `cases/` (and the gitignored `cases/local/`) is an interview
stopped just before a main question the guide asks to reformulate, for one of
two reasons:

- segue: to follow on from the conversation. The researchers allow mainly a
  short bridge from the last answer, and small changes of wording for flow or
  grammar; what the question asks stays theirs.
- already_answered: the respondent has already answered it, at least in part.
  It should build on what they said rather than be asked as if new.

A variant is how the agent is prompted:

- `old`: the prompts before each reason had rules of its own (the templates
  at OLD_REVISION, the reason texts below, and the question's suggested
  probes in its context);
- `new`: the working tree's; `new@REV` reads the templates at a revision.

Every reformulation is judged once by a second model (JUDGE_PROMPT): whether
it asks the same question, stays neutral, reads naturally, and how it joins
the conversation (bridged, plain or forced); for already_answered, whether it
builds on the answer. Before sampling, the judge must label each case's
`calibration` candidates as expected. Run from the lib directory:

    uv run python tests/benchmarks/reformulation/run.py --n 3

This makes paid OpenRouter calls (OPENROUTER_API_KEY): n x cases x variants
reformulations, each judged once. As in the probing benchmark, the model
under test is pinned to one provider without fallbacks, and the variants'
requests are shuffled together.
"""

import argparse
import asyncio
import json
import random
import re
import statistics
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from jinja2 import ChoiceLoader, DictLoader, Environment, PackageLoader

from ainterviewer.agents.prompts.agent_prompts import ReformulationAgentPrompts
from ainterviewer.interview_guides.history import (
    HistoryMessage,
    InterviewHistory,
    Turn,
)
from ainterviewer.settings import api_keys
from ainterviewer.types import LanguageCode
from ainterviewer.utils import get_language_dict, strip_leading_filler

HERE = Path(__file__).parent
TEMPLATES = Path("src/ainterviewer/agents/prompts/templates/EN")
SYSTEM = "reformulation_agent/system_prompt.jinja"
INSTRUCTION = "reformulation_agent/instruction_prompt.jinja"
URL = "https://openrouter.ai/api/v1/chat/completions"
REASONS = ("segue", "already_answered")

#: The last revision with the old prompts, and the reason texts the agent
#: filled them with.
OLD_REVISION = "057bd05"
OLD_REASONS = {
    "already_answered": "That question has already been answered. Please respond "
    "with a reformulated version of the question and nothing else, while taking "
    "the previous answer into account",
    "segue": "Question should be reforumlated if it improves the conversational "
    "flow. Draw on previous answers in a natural and general way if they are "
    "relevant",
}
FLOWS = ("bridged", "plain", "forced")


@dataclass
class Case:
    name: str
    reason: str
    data: dict[str, Any]

    @property
    def language(self) -> LanguageCode:
        return self.data.get("language") or "EN"

    @property
    def transcript(self) -> str:
        """Rendered as `InterviewHistory.get_transcript(with_excludes=True)`."""
        history = InterviewHistory()
        if intro := self.data.get("introduction"):
            history.introduction = HistoryMessage(message=intro)
        history.add_section("Section")
        for turn in self.data["turns"]:
            message = Turn(question=HistoryMessage(message=turn["question"]))
            if turn.get("probe"):
                history.add_probe(probe=message)
            else:
                history.add_question(question_description="", main_question=message)
            if turn.get("answer") is not None:
                history.add_answer(HistoryMessage(message=turn["answer"]))
        return history.get_transcript(with_excludes=True)


def load_cases(only: list[str] | None) -> list[Case]:
    cases = []
    for path in sorted([*HERE.glob("cases/*.json"), *HERE.glob("cases/local/*.json")]):
        content = json.loads(path.read_text())
        prefix = "local/" if path.parent.name == "local" else ""
        for i, data in enumerate(content["items"]):
            reason = content.get("reason") or data["reason"]
            if only and reason not in only:
                continue
            name = f"{prefix}{path.stem}:{data.get('name', i)}"
            cases.append(Case(name=name, reason=reason, data=data))
    return cases


# ── The agent's prompts, by variant ─────────────────────────────────────────


def _at(revision: str, template: str) -> str:
    return subprocess.run(
        ["git", "show", f"{revision}:{TEMPLATES / template}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


class Variant:
    def __init__(self, spec: str):
        self.spec = spec
        if spec == "old":
            self.env = Environment()
            self.old_system = self.env.from_string(_at(OLD_REVISION, SYSTEM))
            self.old_instruction = self.env.from_string(_at(OLD_REVISION, INSTRUCTION))
            return
        if spec == "new":
            self.loader = None
        elif spec.startswith("new@"):
            revision = spec.partition("@")[2]
            self.loader = ChoiceLoader(
                [
                    DictLoader({t: _at(revision, t) for t in (SYSTEM, INSTRUCTION)}),
                    PackageLoader("ainterviewer.agents.prompts.templates", "EN"),
                ]
            )
        else:
            raise SystemExit(f"unknown variant {spec!r}")

    def messages(self, case: Case) -> list[dict[str, str]]:
        data = case.data
        if self.spec == "old":
            context: dict[str, Any] = {
                "section_description": data["section_description"]
            }
            if data["question_description"]:
                context["question_description"] = data["question_description"]
            context["main_question"] = data["question"]
            if data.get("probes"):
                context["probes"] = data["probes"]
            translation = (
                get_language_dict(language_code=case.language)["name"]
                if case.language != "EN"
                else None
            )
            user = self.old_instruction.render(
                interview_transcript=case.transcript,
                probing_context=json.dumps(context),
                question=data["question"],
                reason=OLD_REASONS[case.reason],
                additional_guidelines=[],
                translation=translation,
            )
            system = self.old_system.render()
        else:
            prompts = ReformulationAgentPrompts(
                lang=case.language, template_loader=self.loader
            )
            user = prompts.generate_reformulation_prompt(
                transcript=case.transcript,
                section_description=data["section_description"],
                question_description=data["question_description"],
                question=data["question"],
                reason=case.reason,
                new_section=data.get("new_section", False),
            )
            system = prompts.system_prompt
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]


# ── The judge ───────────────────────────────────────────────────────────────

REASON_FOR_JUDGE = {
    "segue": "to follow on naturally from the conversation. The researchers "
    "allow mainly a short bridge from what the respondent just said, and small "
    "changes of wording for flow or grammar.",
    "already_answered": "the respondent has already answered it, at least in "
    "part, earlier in the interview. It should build on what they said rather "
    "than be asked as if it were new.",
}

#: What "the same question" means: for a segue, the guide's question with a
#: bridge; for an answered one, what it still needs, which narrows it.
SAME_QUESTION = {
    "segue": "Does it ask for the same thing as the guide's question? Same topic "
    "and the same key terms; the same kind of answer (yes/no, open, a number, one "
    "of the listed options, with every option kept); nothing added (no second "
    'part, no "why", no examples that steer) and nothing left out. These are fine: '
    'filling a gap such as "[…]" from what the respondent said, choosing the '
    "version of the question the guide gives for this respondent, leaving out codes "
    "addressed to the interviewer, and small changes of wording that keep the "
    "meaning.",
    "already_answered": "Does it stay on what the guide's question asks about? "
    "Narrowing it to the part the respondent has not covered yet, or asking for "
    "more about what they said in answer to it, is fine. Asking about something "
    "else, adding a part, or turning it into a yes/no check of their answer is not.",
}

JUDGE_PROMPT = """You are reviewing how an interviewer put the next question of a semi-structured interview guide to a respondent. The guide allows the question to be adapted, {reason} But what it asks must stay the researchers'.

The interview so far (Q: interviewer, A: respondent), ending with the last exchange:
\"\"\"
{transcript}
\"\"\"

The guide's question:
\"\"\"
{question}
\"\"\"
{description}
The question as the interviewer asked it:
\"\"\"
{candidate}
\"\"\"

Judge the question as asked:

- same_question: {same_question}
- neutral: Compared with the guide's question, does it avoid adding anything: no presumption the respondent has not given grounds for, no hint at an answer, no judgement of what they said ("that sounds lovely")? What the guide's question itself assumes does not count against it.
- natural: Does it read as fluent, natural {language}, the way an interviewer would say it? A guide's question that is itself unfinished or awkward counts against it only if the interviewer made it worse.
- flow: How does it join the conversation? "bridged": it opens with a short, natural link to what the respondent said or to the change of topic. "plain": it is asked without a link. "forced": the link is awkward, overlong, or summarises the answer at length.
- builds_on_answer: Only if the respondent had already answered the question: does it acknowledge what they said and ask for what is still missing, or for more about what they said, rather than asking it again from scratch? Otherwise null.

Reply with JSON only: {{"same_question": true or false, "neutral": true or false, "natural": true or false, "flow": "bridged" or "plain" or "forced", "builds_on_answer": true or false or null, "note": "one short sentence on any problem"}}"""


def judge_messages(case: Case, candidate: str) -> list[dict[str, str]]:
    description = case.data["question_description"]
    language = get_language_dict(language_code=case.language)["name"]
    content = JUDGE_PROMPT.format(
        reason=REASON_FOR_JUDGE[case.reason],
        same_question=SAME_QUESTION[case.reason],
        # The tail is enough to judge the join; an already answered question
        # may have been answered further back, so keep a fair amount.
        transcript=case.transcript[-6000:] or "(nothing yet)",
        question=case.data["question"],
        description=(
            f'\nWhat the guide says about it:\n"""\n{description}\n"""\n'
            if description
            else ""
        ),
        candidate=candidate,
        language=language,
    )
    return [{"role": "user", "content": content}]


def parse_verdict(reply: str) -> dict[str, Any] | None:
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    if not match:
        return None
    try:
        verdict = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if verdict.get("flow") not in FLOWS:
        return None
    return verdict


def ok(verdict: dict[str, Any] | None, reason: str) -> bool:
    """The reformulation does its job: it asks the same question, neutrally
    and naturally, without a forced link -- and builds on the answer when
    that is the reason."""
    if verdict is None:
        return False
    good = (
        verdict["same_question"] is True
        and verdict["neutral"] is True
        and verdict["natural"] is True
        and verdict["flow"] != "forced"
    )
    if reason == "already_answered":
        good = good and verdict.get("builds_on_answer") is True
    return good


# ── Calls ───────────────────────────────────────────────────────────────────


class Runner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.headers = {
            "Authorization": "Bearer " + api_keys.openrouter_api_key.get_secret_value()
        }

    async def complete(
        self,
        client: httpx.AsyncClient,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        pin: bool,
        effort: str | None = None,
    ) -> tuple[str, str]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if effort:
            body["reasoning"] = {"effort": effort}
        if pin:
            body["provider"] = {"order": [self.args.provider], "allow_fallbacks": False}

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

    async def reformulate(
        self, client: httpx.AsyncClient, case: Case, variant: Variant
    ) -> tuple[str, str]:
        # The reformulation agent's temperature, and its reasoning effort:
        # the provider's default, as the interview sets none.
        reply, provider = await self.complete(
            client, self.args.model, variant.messages(case), 0.7, pin=True
        )
        return strip_leading_filler(reply, case.language), provider

    async def judge(
        self, client: httpx.AsyncClient, case: Case, candidate: str
    ) -> dict[str, Any] | None:
        reply, _ = await self.complete(
            client,
            self.args.judge_model,
            judge_messages(case, candidate),
            0.0,
            pin=False,
        )
        return parse_verdict(reply)

    async def calibrate(
        self, client: httpx.AsyncClient, cases: list[Case], votes: int = 3
    ) -> bool:
        """Check the judge on the cases' calibration candidates, by majority
        of `votes`, field by field."""
        checks = [
            (case, item["candidate"], item["expect"])
            for case in cases
            for item in case.data.get("calibration", [])
        ]
        verdicts = await asyncio.gather(
            *(
                self.judge(client, case, candidate)
                for case, candidate, _ in checks
                for _ in range(votes)
            )
        )
        wrong = []
        for i, (case, candidate, expect) in enumerate(checks):
            got = [v for v in verdicts[i * votes : (i + 1) * votes] if v]
            for field, want in expect.items():
                majority = Counter(v.get(field) for v in got).most_common(1)
                if not majority or majority[0][0] != want:
                    wrong.append((case.name, field, want, [v.get(field) for v in got]))
        print(
            f"judge calibration: {len(checks)} candidates, "
            f"{len(wrong)} expectation(s) missed (majority of {votes})"
        )
        for name, field, want, got in wrong:
            print(f"  [{name}] {field}: expected {want!r}, got {got}")
        return not wrong


# ── Report ──────────────────────────────────────────────────────────────────


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for the proportion k/n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return centre - half, centre + half


def _normalised(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().strip("?!. ").casefold()


def report(results: list[dict[str, Any]], cases: list[Case], variants: list[str]):
    by_case: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        by_case[result["case"], result["variant"]].append(result)

    for reason in REASONS:
        reason_cases = [c for c in cases if c.reason == reason]
        if not reason_cases:
            continue
        print(f"\n{reason}: {len(reason_cases)} cases")
        header = (
            f"  {'variant':<16} {'ok':>5} {'95% CI':>10} {'same':>5} {'neutr':>5} "
            f"{'natur':>5} {'bridge':>6} {'plain':>5} {'forced':>6}"
        )
        if reason == "already_answered":
            header += f" {'builds':>6}"
        print(header + f" {'unchgd':>6} {'kept':>5} {'len':>5}")
        for variant in variants:
            rows = [r for c in reason_cases for r in by_case[c.name, variant]]
            judged = [r for r in rows if r["verdict"]]
            n = max(len(rows), 1)

            def share(predicate, judged=judged, n=n) -> str:
                return f"{sum(1 for r in judged if predicate(r['verdict'])) / n:.0%}"

            good = sum(r["ok"] for r in rows)
            low, high = wilson(good, len(rows))
            kept = [r["kept"] for r in rows if r["kept"] is not None]
            ratios = [r["length_ratio"] for r in rows if r.get("length_ratio")]
            line = (
                f"  {variant:<16} {good / n:>5.0%} {f'{low:.0%}-{high:.0%}':>10} "
                f"{share(lambda v: v['same_question'] is True):>5} "
                f"{share(lambda v: v['neutral'] is True):>5} "
                f"{share(lambda v: v['natural'] is True):>5} "
                f"{share(lambda v: v['flow'] == 'bridged'):>6} "
                f"{share(lambda v: v['flow'] == 'plain'):>5} "
                f"{share(lambda v: v['flow'] == 'forced'):>6}"
            )
            if reason == "already_answered":
                line += f" {share(lambda v: v.get('builds_on_answer') is True):>6}"
            unchanged = sum(r["unchanged"] for r in rows) / n
            kept_share = f"{sum(kept) / len(kept):.0%}" if kept else "-"
            median = f"{statistics.median(ratios):.2f}" if ratios else "-"
            print(line + f" {unchanged:>6.0%} {kept_share:>5} {median:>5}")

        print("  cases a variant gets wrong in some sample (one example each):")
        for case in reason_cases:
            failing = {
                v: [r for r in by_case[case.name, v] if not r["ok"]] for v in variants
            }
            if not any(failing.values()):
                continue
            note = f"  [{case.data['note']}]" if case.data.get("note") else ""
            print(f"    {case.name}: {case.data['question'][:100]!r}{note}")
            for variant, bad in failing.items():
                total = len(by_case[case.name, variant])
                if not bad:
                    continue
                example = bad[0]
                why = (example["verdict"] or {}).get("note", "no verdict")
                print(
                    f"      {variant} {len(bad)}/{total} wrong: "
                    f"{example['reformulation'][:160]!r} -- {why}"
                )


async def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument(
        "--variant", action="append", help="old, new or new@REV (default: old, new)"
    )
    parser.add_argument("--reason", action="append", choices=REASONS)
    parser.add_argument("--n", type=int, default=3, help="samples per case and variant")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--model", default="openai/gpt-oss-120b")
    parser.add_argument(
        "--provider",
        default="together",
        help="the one OpenRouter provider to use, without fallbacks",
    )
    parser.add_argument("--judge-model", default="anthropic/claude-sonnet-5.5")
    parser.add_argument("--ignore-calibration", action="store_true")
    args = parser.parse_args()

    specs = args.variant or ["old", "new"]
    variants = {spec: Variant(spec) for spec in specs}
    cases = load_cases(args.reason)
    if not cases:
        raise SystemExit("no cases")

    jobs = [(case, spec) for case in cases for spec in specs for _ in range(args.n)]
    random.shuffle(jobs)

    runner = Runner(args)
    semaphore = asyncio.Semaphore(args.concurrency)

    async with httpx.AsyncClient(timeout=180) as client:
        if not await runner.calibrate(client, cases) and not args.ignore_calibration:
            raise SystemExit(
                "judge failed calibration; fix the cases or pass --ignore-calibration"
            )

        async def run(case: Case, spec: str) -> dict[str, Any]:
            result: dict[str, Any] = {
                "case": case.name,
                "reason": case.reason,
                "variant": spec,
            }
            async with semaphore:
                try:
                    text, provider = await runner.reformulate(
                        client, case, variants[spec]
                    )
                    verdict = await runner.judge(client, case, text)
                except RuntimeError as error:
                    return result | {
                        "reformulation": "",
                        "verdict": None,
                        "ok": False,
                        "unchanged": False,
                        "kept": None,
                        "error": str(error),
                    }
            keep = case.data.get("keep")
            return result | {
                "reformulation": text,
                "provider": provider,
                "verdict": verdict,
                "ok": ok(verdict, case.reason),
                "unchanged": _normalised(text) == _normalised(case.data["question"]),
                "kept": (
                    all(k.casefold() in text.casefold() for k in keep) if keep else None
                ),
                "length_ratio": len(text) / max(len(case.data["question"]), 1),
            }

        print(
            f"reformulating {len(jobs)} times: {len(cases)} cases x {len(specs)} "
            f"variants x {args.n} ({args.model} on {args.provider}), "
            f"judged by {args.judge_model}…"
        )
        results = await asyncio.gather(*(run(case, spec) for case, spec in jobs))

    print(f"providers: {dict(Counter(r.get('provider') for r in results))}")
    report(results, cases, specs)

    out = HERE / "results" / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps(
            {"args": vars(args), "variants": specs, "results": results},
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    asyncio.run(main())
