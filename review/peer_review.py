from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping

from .meta_review import aggregate_reviews


REVIEW_SCHEMA_HINT = {
    "summary": "one paragraph summary",
    "decision": "accept|reject|revise",
    "score": "0-10 numeric score",
    "strengths": ["..."],
    "concerns": ["..."],
    "requested_changes": ["..."],
}


@dataclass
class AgentCommandConfig:
    name: str
    command_template: List[str]
    model: str
    timeout_seconds: int = 180

    def render(self, prompt: str, prompt_file: str, output_file: str | None = None) -> List[str]:
        rendered = []
        for token in self.command_template:
            rendered.append(
                token.format(
                    model=self.model,
                    prompt=prompt,
                    prompt_file=prompt_file,
                    output_file=output_file or "",
                )
            )
        return rendered


@dataclass
class ReviewTurn:
    reviewer: str
    role: str
    prompt: str
    raw_output: str
    parsed_review: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PeerReviewSession:
    generator: str
    reviewer: str
    rounds: int
    turns: List[ReviewTurn] = field(default_factory=list)
    meta_review: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "generator": self.generator,
            "reviewer": self.reviewer,
            "rounds": self.rounds,
            "turns": [turn.to_dict() for turn in self.turns],
            "meta_review": self.meta_review,
        }


class PeerReviewCoordinator:
    def __init__(
        self,
        generator_agent: AgentCommandConfig,
        reviewer_agent: AgentCommandConfig,
        rounds: int = 2,
    ) -> None:
        self.generator_agent = generator_agent
        self.reviewer_agent = reviewer_agent
        self.rounds = rounds

    def review(
        self,
        idea: Mapping[str, Any],
        literature_map: Mapping[str, Any] | None,
        experiment_summary: Mapping[str, Any] | None,
    ) -> PeerReviewSession:
        session = PeerReviewSession(
            generator=self.generator_agent.name,
            reviewer=self.reviewer_agent.name,
            rounds=self.rounds,
        )
        draft_context = ""
        latest_generator_review: Dict[str, Any] = {}
        latest_reviewer_review: Dict[str, Any] = {}

        for round_idx in range(1, self.rounds + 1):
            draft_prompt = self._generator_prompt(
                round_idx=round_idx,
                idea=idea,
                literature_map=literature_map,
                experiment_summary=experiment_summary,
                reviewer_feedback=latest_reviewer_review,
            )
            generator_turn = self._run_agent(self.generator_agent, "generator", draft_prompt)
            session.turns.append(generator_turn)
            latest_generator_review = generator_turn.parsed_review

            review_prompt = self._reviewer_prompt(
                round_idx=round_idx,
                idea=idea,
                literature_map=literature_map,
                experiment_summary=experiment_summary,
                generator_review=latest_generator_review,
            )
            reviewer_turn = self._run_agent(self.reviewer_agent, "reviewer", review_prompt)
            session.turns.append(reviewer_turn)
            latest_reviewer_review = reviewer_turn.parsed_review
            draft_context = reviewer_turn.raw_output

            if latest_reviewer_review.get("decision", "").lower() == "accept" and round_idx >= 1:
                break

        session.meta_review = aggregate_reviews(
            [
                {"reviewer": session.generator, **latest_generator_review},
                {"reviewer": session.reviewer, **latest_reviewer_review},
            ]
        ).to_dict()
        if draft_context:
            session.meta_review["final_reviewer_output"] = draft_context
        return session

    def _run_agent(self, config: AgentCommandConfig, role: str, prompt: str, max_retries: int = 2) -> ReviewTurn:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
            handle.write(prompt)
            prompt_file = handle.name
        with tempfile.NamedTemporaryFile("w", suffix="_output.json", delete=False) as out_handle:
            output_file = out_handle.name
        command = config.render(prompt=prompt, prompt_file=prompt_file, output_file=output_file)
        raw_output = None
        try:
            for attempt in range(max_retries + 1):
                try:
                    result = subprocess.run(
                        command,
                        capture_output=True,
                        text=True,
                        timeout=config.timeout_seconds,
                        check=False,
                    )
                    if result.returncode == 0:
                        # Try to read from output file first (codex --output-last-message)
                        try:
                            raw_output = Path(output_file).read_text().strip() if output_file else result.stdout.strip()
                        except Exception:
                            raw_output = result.stdout.strip()
                        if not raw_output:
                            raw_output = result.stdout.strip()
                        break
                    err = result.stderr + result.stdout
                    if is_rate_limit_error(err):
                        if attempt < max_retries:
                            backoff = RATE_LIMIT_BACKOFF_SECONDS[min(attempt, len(RATE_LIMIT_BACKOFF_SECONDS)-1)]
                            print(f"[RATE LIMIT] {config.name} hit limit, backing off {backoff}s (attempt {attempt+1}/{max_retries})")
                            time_module.sleep(backoff)
                            continue
                    raw_output = json.dumps({"summary": f"{config.name} failed: {err[:300]}", "decision": "revise", "score": 0, "strengths": [], "concerns": [err[:300]], "requested_changes": []})
                    break
                except subprocess.TimeoutExpired:
                    if attempt < max_retries:
                        backoff = RATE_LIMIT_BACKOFF_SECONDS[min(attempt, len(RATE_LIMIT_BACKOFF_SECONDS)-1)]
                        print(f"[TIMEOUT] {config.name} timed out, backing off {backoff}s")
                        time_module.sleep(backoff)
                        continue
                    raw_output = json.dumps({"summary": "timeout", "decision": "revise", "score": 0, "strengths": [], "concerns": ["timeout"], "requested_changes": []})
                    break
                except FileNotFoundError:
                    raw_output = json.dumps({"summary": f"{config.name} not found", "decision": "revise", "score": 0, "strengths": [], "concerns": ["CLI not found"], "requested_changes": []})
                    break
            if raw_output is None:
                raw_output = json.dumps({"summary": "max retries exceeded", "decision": "revise", "score": 0, "strengths": [], "concerns": ["max retries"], "requested_changes": []})
        finally:
            Path(prompt_file).unlink(missing_ok=True)
            if output_file:
                Path(output_file).unlink(missing_ok=True)
        parsed = _extract_review_json(raw_output)
        return ReviewTurn(
            reviewer=config.name,
            role=role,
            prompt=prompt,
            raw_output=raw_output,
            parsed_review=parsed,
        )

    def _generator_prompt(
        self,
        round_idx: int,
        idea: Mapping[str, Any],
        literature_map: Mapping[str, Any] | None,
        experiment_summary: Mapping[str, Any] | None,
        reviewer_feedback: Mapping[str, Any],
    ) -> str:
        payload = {
            "round": round_idx,
            "task": "Draft a self-critical experiment assessment before peer review.",
            "idea": idea,
            "literature_map": literature_map,
            "experiment_summary": experiment_summary,
            "reviewer_feedback": reviewer_feedback,
            "required_json_schema": REVIEW_SCHEMA_HINT,
        }
        return _prompt_with_json(payload)

    def _reviewer_prompt(
        self,
        round_idx: int,
        idea: Mapping[str, Any],
        literature_map: Mapping[str, Any] | None,
        experiment_summary: Mapping[str, Any] | None,
        generator_review: Mapping[str, Any],
    ) -> str:
        payload = {
            "round": round_idx,
            "task": (
                "Review the generator agent's assessment. Challenge unsupported claims, "
                "flag novelty issues, and decide accept/reject/revise."
            ),
            "idea": idea,
            "literature_map": literature_map,
            "experiment_summary": experiment_summary,
            "generator_review": generator_review,
            "required_json_schema": REVIEW_SCHEMA_HINT,
        }
        return _prompt_with_json(payload)


def default_codex_agent(model: str = "gpt-5.6-terra") -> AgentCommandConfig:
    return AgentCommandConfig(
        name="codex",
        command_template=["bash", "-c", "codex exec --model {model} --output-last-message {output_file} - < {prompt_file}"],
        model=model,
    )


def default_claude_agent(model: str = "gpt-5.6-terra") -> AgentCommandConfig:
    # Uses codex because claude CLI requires ANTHROPIC_API_KEY which is not available
    return AgentCommandConfig(
        name="codex-reviewer",
        command_template=["bash", "-c", "codex exec --model {model} --output-last-message {output_file} - < {prompt_file}"],
        model=model,
    )


def _prompt_with_json(payload: Mapping[str, Any]) -> str:
    return (
        "Respond with JSON only.\n"
        "The JSON must match the provided schema shape and use concise strings.\n\n"
        f"{json.dumps(payload, indent=2)}\n"
    )


def _extract_review_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    if not text:
        return {"decision": "revise", "summary": "No output returned.", "concerns": ["Empty reviewer output."]}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    return {
        "decision": "revise",
        "summary": text[:500],
        "concerns": ["Reviewer output was not valid JSON."],
        "requested_changes": ["Adjust CLI prompt/template so the agent returns JSON only."],
    }

# === RATE LIMIT HANDLING ===
import time as time_module

RATE_LIMIT_BACKOFF_SECONDS = [30, 60, 120]  # 30s, 1m, 2m — then give up

def is_rate_limit_error(error_output: str) -> bool:
    """Detect rate limit from subprocess output."""
    rl_indicators = [
        "429", "rate limit", "rate_limit", "RATE_LIMIT",
        "too many requests", "quota exceeded", "max retries",
        "Slow down", "slow down", "retry after", "Retry-After",
        "anthropic rate limit", "openai rate limit", "api rate limit",
        "context window full", "token limit", "max tokens"
    ]
    output_lower = error_output.lower()
    return any(indicator.lower() in output_lower for indicator in rl_indicators)
