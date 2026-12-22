"""Data model definitions for the shared judge module.

Location: shared/judge/models.py
Summary: Typed dataclasses for rubric definitions, judge scores, aggregate
         results, and judge execution configuration. These models are generic
         and consumed by both the Evaluator and SynthChat pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class RubricDef:
    """A loaded rubric definition from YAML.

    Attributes:
        key: Filename stem used as identifier (e.g., "tool_call_quality").
        name: Human-readable display name.
        description: What this rubric evaluates.
        scope: Which part of the response to judge (e.g., "response", "tool_call").
        pass_threshold: Score >= this means pass (0.0-1.0).
        judge_prompt: Prompt template with {variables} for the judge LLM.
        output_schema: JSON Schema dict for structured LLM output.
        improver_prompt: Prompt template for improvement (SynthChat only, None for Evaluator).
        dimensions: Optional machine-readable per-dimension weights. When present,
            the judge emits a bare per-dimension {reasoning, score} for each entry
            and OUR code (JudgeService._parse_scores) computes the weighted composite
            score = sum(weight_i * score_i); the judge LLM does NOT compute any
            composite. Each entry is a dict with keys: ``key`` (matches the
            output_schema dimension property name), ``name`` (human-readable), and
            ``weight`` (float). Weights are expected to sum to 1.0. None for legacy
            single-composite rubrics, which fall back to the ``<key>_score`` path.
        weights_ratified: When True, the dimension weights are a ratified, stable
            contract and a sum != 1.0 (beyond tolerance) is a hard error. When
            False/None (placeholder rubrics pending client sign-off), a non-unit
            weight sum is normalized-and-warned instead of failing the run.
        quality_gate: Optional, generic config for a SECOND selection composite
            that pulls "safety floor" dimensions OUT of the weighted score and
            treats them as hard gates instead (floors-as-gates). Absent (None),
            behavior is byte-identical: only the weighted ``score`` composite is
            computed. When present it is a dict with three keys, all generic so
            the engine carries no domain knowledge (the actual dimension names,
            threshold, and weights live in the rubric YAML):
              * ``floor_dims`` (list[str]): dimension keys that act as hard gates.
              * ``floor_threshold`` (float): any floor dim scoring below this
                eliminates the case (gated composite -> 0.0).
              * ``quality_weights`` (dict[str, float]): the weights over the
                NON-floor "quality" dimensions used to compute the gated composite
                when all floors pass. Keys must be dimensions present in
                ``dimensions``; the engine FAILS CLOSED if a configured floor or
                quality key is absent from the judge's per-dimension output (see
                JudgeService._score_dimensioned_rubric).
        version: Optional version label from the rubric file.
        sha256: Hash of the rubric file's text (line endings as LF), so a saved
            score can be traced to the exact rubric.
    """

    key: str
    name: str
    description: str
    scope: str
    pass_threshold: float
    judge_prompt: str
    output_schema: Dict[str, Any]
    improver_prompt: Optional[str] = None
    dimensions: Optional[List[Dict[str, Any]]] = None
    weights_ratified: bool = False
    quality_gate: Optional[Dict[str, Any]] = None
    version: Optional[str] = None
    sha256: Optional[str] = None


@dataclass
class JudgeScore:
    """Score from a single rubric evaluation.

    Attributes:
        rubric_key: Identifier matching the RubricDef key.
        rubric_name: Human-readable rubric name.
        score: Numeric score from 0.0 to 1.0. For a dimensioned rubric this is the
            weighted composite our code computes from the per-dimension scores
            (the SELECTION/scoring view); for a legacy single-composite rubric it
            is the bare ``<key>_score`` the judge emitted.
        passed: Whether score >= pass_threshold.
        pass_threshold: The threshold used for this rubric.
        feedback: LLM's explanation text (from the feedback field).
        per_dimension: For a dimensioned rubric, the per-dimension AUDIT view that
            must survive in the record for editorial review and judge-human
            calibration: an ordered list of dicts, one per dimension, each carrying
            ``key``, ``name``, ``weight``, ``reasoning`` (the judge's reason-first
            justification), and ``score`` (the bare per-dimension score). None for
            legacy single-composite rubrics.
        quality_gated_score: Optional SECOND composite, populated only when the
            rubric carries a ``quality_gate`` config (floors-as-gates). It is the
            renormalized quality-only composite, or 0.0 when any floor dimension
            scored below the configured floor_threshold (hard-eliminate). None when
            no quality_gate is configured, so the default-off path is byte-identical
            and downstream readers (reporting) emit no gated stat. This is a
            SELECTION-alternative view; the weighted ``score`` above is untouched.
        failed_floors: With JudgeConfig.strict, the keys of the
            ``quality_gate.floor_dims`` that scored below ``floor_threshold``.
            Any one of them fails the rubric whatever the weighted score is.
    """

    rubric_key: str
    rubric_name: str
    score: float
    passed: bool
    pass_threshold: float
    feedback: Optional[str] = None
    per_dimension: Optional[List[Dict[str, Any]]] = None
    quality_gated_score: Optional[float] = None
    failed_floors: Optional[List[str]] = None


@dataclass
class JudgeResult:
    """Aggregate result from judging across all rubrics.

    Attributes:
        passed: Overall pass (all rubrics passed). ``None`` when
            JudgeConfig.strict is set and there is no verdict (see ``error``).
        scores: Per-rubric JudgeScore instances.
        raw_output: Raw structured output dict from the LLM.
        error: Error message if the judge call failed.
        latency_s: Judge call latency in seconds.
        raw_text: With JudgeConfig.strict, the reply's text when it could not be
            read as JSON (if the client kept it).
        side_items: Marks asked for beside the rubrics (JudgeService.judge
            ``side_items``): ``{key, name, reasoning, score}`` each. A mark the
            judge left out or garbled has score None and an ``error``. When the
            reply itself broke off inside these marks, ``raw_text`` keeps it.
    """

    passed: Optional[bool]
    scores: List[JudgeScore] = field(default_factory=list)
    raw_output: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    latency_s: Optional[float] = None
    raw_text: Optional[str] = None
    side_items: Optional[List[Dict[str, Any]]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict for JSON output.

        Follows the same pattern as BehaviorValidationResult and
        ValidationResult for consistent serialization across the pipeline.
        """
        return {
            "passed": self.passed,
            "scores": [
                {
                    "rubric_key": s.rubric_key,
                    "rubric_name": s.rubric_name,
                    "score": s.score,
                    "passed": s.passed,
                    "pass_threshold": s.pass_threshold,
                    "feedback": s.feedback,
                    "per_dimension": s.per_dimension,
                    "quality_gated_score": s.quality_gated_score,
                }
                for s in self.scores
            ],
            "raw_output": self.raw_output,
            "error": self.error,
            "latency_s": self.latency_s,
        }


@dataclass
class JudgeConfig:
    """Configuration for judge execution behavior.

    This configures how the judge interprets LLM output, not LLM connectivity
    (which comes from shared/llm/LLMConfig).

    Attributes:
        feedback_field: Name of the feedback field in the combined schema.
        score_field_suffix: Suffix appended to rubric keys to form score field names.
        temperature: Sampling temperature for judge calls (low for consistency);
            None omits it from the request (required for gpt-5-family reasoning
            models, which reject the temperature parameter entirely).
        max_tokens: Maximum tokens for judge LLM response.
        reasoning_effort: gpt-5-family reasoning effort (minimal|low|medium|high)
            for judge calls; "minimal" by default. None omits the reasoning field.
        strict: Judge dimensioned rubrics only, and never guess. The schema is
            built from ``dimensions`` and the server is asked to enforce it. A
            missing or malformed dimension, or empty reasoning, is an error with
            no verdict (``passed`` is None) instead of a 0. A floor dimension
            below its threshold fails the rubric.
    """

    feedback_field: str = "overall_feedback"
    score_field_suffix: str = "_score"
    temperature: Optional[float] = None
    max_tokens: int = 2048
    reasoning_effort: Optional[str] = "minimal"
    strict: bool = False

    def __post_init__(self) -> None:
        valid = ("minimal", "low", "medium", "high")
        if self.reasoning_effort is not None and self.reasoning_effort not in valid:
            raise ValueError(
                f"reasoning_effort must be one of {valid} or None, "
                f"got {self.reasoning_effort!r}"
            )
