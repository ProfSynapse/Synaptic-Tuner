"""Judge service -- execute LLM judge calls and parse results.

Location: shared/judge/judge_service.py
Summary: Executes a single LLM judge call via BaseLLMClient.structured_output(),
         parses the raw structured output into typed JudgeResult with per-rubric
         JudgeScore instances. On LLM errors, returns a failed JudgeResult with
         the error message instead of raising. Used by both Evaluator (via
         JudgeValidator) and SynthChat consumers.
"""

import difflib
import json
import logging
import math
import re
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

from shared.llm import BaseLLMClient

from .models import JudgeConfig, JudgeResult, JudgeScore, RubricDef
from .schema_builder import SchemaBuilder, dimension_schema

logger = logging.getLogger(__name__)

# Allowed drift when checking that a dimensioned rubric's weights sum to 1.0.
# Tolerates floating-point accumulation (e.g. 0.35+0.25+0.25+0.15) without
# masking a genuinely mis-summed weight set.
WEIGHT_SUM_TOLERANCE = 1e-6


def _entry_problems(key: str, entry: Any) -> List[str]:
    """What stops one ``{reasoning, score}`` entry from being a real mark."""
    if not isinstance(entry, dict):
        return [f"{key} is missing" if entry is None else f"{key} is not an object"]
    problems = []
    extra = sorted(str(name) for name in entry if name not in {"reasoning", "score"})
    if extra:
        problems.append(f"{key} has extra fields ({', '.join(extra)})")
    reasoning, score = entry.get("reasoning"), entry.get("score")
    if not isinstance(reasoning, str) or not reasoning.strip():
        problems.append(f"{key} has no reasoning")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        problems.append(f"{key} has no numeric score")
    elif not 0.0 <= score <= 1.0:
        problems.append(f"{key} scores {score}, outside 0.0 to 1.0")
    return problems


def _mark_name(key: Any, side_items: Sequence[Mapping[str, str]]) -> Optional[str]:
    """The mark of ``side_items`` a key names; hyphens and spaces count as underscores."""
    name = re.sub(r"[-\s]", "_", str(key).strip())
    return name if any(item["key"] == name for item in side_items) else None


def _marks(raw_output: Mapping[str, Any], side_items: Sequence[Mapping[str, str]]) -> Dict[str, Any]:
    """The marks beside the rubric by their own names. One that is given twice counts as missing."""
    marks: Dict[str, Any] = {}
    for key, value in raw_output.items():
        name = _mark_name(key, side_items)
        if name is not None:
            marks[name] = None if name in marks else value
    return marks


def _misspelled(raw_output: Mapping[str, Any], rubrics: List[RubricDef], side_items: Sequence[Mapping[str, str]]) -> set:
    """Keys that can only be a mark of ``side_items`` with a slip in its name.

    Such a mark counts as missing. Any other unknown key stays unknown, and
    then there is no verdict.
    """
    known = {dimension["key"] for rubric in rubrics for dimension in rubric.dimensions or []}
    given = {_mark_name(key, side_items) for key in raw_output}
    absent = [item["key"] for item in side_items if item["key"] not in given]
    return {key for key in raw_output if key not in known and _close(key, absent)}


def _close(key: Any, names: Sequence[str]) -> bool:
    return bool(difflib.get_close_matches(str(key).strip().lower(), names, n=1, cutoff=0.85))


def _read_broken_off(
    text: Any, rubrics: List[RubricDef], side_items: Sequence[Mapping[str, str]]
) -> Optional[Dict[str, Any]]:
    """The rubric's items from a reply that only went wrong inside the marks beside it.

    That is a reply cut off after the last rubric item, or one that gives a
    mark twice. None when any rubric item is missing, unfinished or repeated:
    then there is nothing to rely on.
    """
    if not isinstance(text, str):
        return None
    wanted = {dimension["key"] for rubric in rubrics for dimension in rubric.dimensions or []}
    beside = {item["key"] for item in side_items}
    found: Dict[str, Any] = {}
    twice = set()

    def unique(pairs):
        if len({key for key, _ in pairs}) != len(pairs):
            raise ValueError("a key is there twice")
        return dict(pairs)

    decoder = json.JSONDecoder(object_pairs_hook=unique)
    rest = text.rsplit("</think>", 1)[-1]
    if "{" not in rest or "<think>" in rest:
        return None
    rest = rest[rest.index("{") + 1 :].lstrip()
    while rest and not rest.startswith("}"):
        try:
            key, end = decoder.raw_decode(rest)
            after = rest[end:].lstrip()
            if not isinstance(key, str) or not after.startswith(":"):
                break
            value, end = decoder.raw_decode(after[1:].lstrip())
        except ValueError:
            break
        rest = after[1:].lstrip()[end:].lstrip().removeprefix(",").lstrip()
        key = _mark_name(key, side_items) or key
        if key in found:
            if key not in beside:
                return None
            twice.add(key)
        found[key] = value
    if not wanted <= set(found):
        return None
    if rest.startswith("}") and rest[1:].strip().strip("`").strip():
        return None  # whole, with something else after it
    if rest and not rest.startswith("}"):
        # Nothing in the unread part may be anything but these marks.
        name = re.sub(r"[-\s]", "_", rest.lstrip('"').split('"', 1)[0])
        if name and not any(key.startswith(name) for key in beside) and not _close(name, sorted(beside)):
            return None
        for key in re.findall(r'"([^"\\]*)"\s*:', rest):
            if key not in {"reasoning", "score"} and not _mark_name(key, side_items) and not _close(key, sorted(beside)):
                return None
    return {key: value for key, value in found.items() if key not in twice}


def _side_item(item: Mapping[str, str], entry: Any) -> Dict[str, Any]:
    problems = _entry_problems(item["key"], entry)
    if problems:
        return {"key": item["key"], "name": item["name"], "reasoning": None, "score": None, "error": "; ".join(problems)}
    return {"key": item["key"], "name": item["name"], "reasoning": entry["reasoning"], "score": entry["score"]}


class JudgeService:
    """Execute judge LLM calls and parse results into JudgeResult.

    Owns a SchemaBuilder instance (composition) to build the combined schema
    from the rubrics passed to each judge() call.

    Args:
        llm_client: A BaseLLMClient implementation for LLM API calls.
        judge_config: Configuration for judge execution behavior.
    """

    def __init__(
        self,
        llm_client: BaseLLMClient,
        judge_config: JudgeConfig,
    ):
        self.llm_client = llm_client
        self.schema_builder = SchemaBuilder(judge_config)
        self.judge_config = judge_config

    def judge(
        self,
        prompt: str,
        rubrics: List[RubricDef],
        system_prompt: Optional[str] = None,
        side_items: Sequence[Mapping[str, str]] = (),
    ) -> JudgeResult:
        """Execute judge call and return structured result.

        Args:
            prompt: Rendered judge prompt (template variables already filled).
            rubrics: Rubrics to judge against (defines schema and thresholds).
            system_prompt: Optional system-level instruction for the judge LLM.
            side_items: With JudgeConfig.strict, more ``{key, name}`` items to
                mark in the same reply. They come back in
                ``JudgeResult.side_items`` and never change a rubric's score,
                pass or verdict, whatever the judge says or leaves out.

        Returns:
            JudgeResult with scores for each rubric. On LLM error, returns
            JudgeResult(passed=False, error=str(exc)) instead of raising. With
            JudgeConfig.strict an error means no verdict: ``passed`` is None and
            the reply is kept in ``raw_output`` or ``raw_text``.
        """
        strict = self.judge_config.strict
        raw_output = None
        latency = None
        try:
            # Build combined schema from all rubrics
            schema = self.schema_builder.build(rubrics)
            if side_items:
                extra = dimension_schema("side items", [dict(item) for item in side_items])
                schema["properties"].update(extra["properties"])
                schema["required"].extend(extra["required"])

            # Assemble messages
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            # Call LLM with timing
            start = time.perf_counter()
            # reasoning_effort is only meaningful for the openai_responses
            # provider (gpt-5-family judge); other providers ignore it.
            raw_text = None
            try:
                raw_output = self.llm_client.structured_output(
                    messages=messages,
                    schema=schema,
                    temperature=self.judge_config.temperature,
                    max_tokens=self.judge_config.max_tokens,
                    reasoning_effort=self.judge_config.reasoning_effort,
                    **({"enforce_schema": True} if strict else {}),
                ).value
            except Exception as exc:
                raw_text = getattr(exc, "raw_response", None)
                raw_output = _read_broken_off(raw_text, rubrics, side_items) if side_items else None
                if raw_output is None:
                    raise
            latency = time.perf_counter() - start

            # Parse raw output into per-rubric scores
            marks = _marks(raw_output, side_items)
            asked_beside = {key for key in raw_output if _mark_name(key, side_items)} | _misspelled(raw_output, rubrics, side_items)
            scores = self._parse_scores(
                {key: value for key, value in raw_output.items() if key not in asked_beside} if side_items else raw_output,
                rubrics,
            )
            overall_passed = all(s.passed for s in scores)

            return JudgeResult(
                passed=overall_passed,
                scores=scores,
                raw_output=raw_output,
                error=None,
                latency_s=round(latency, 3),
                raw_text=raw_text,
                side_items=[_side_item(item, marks.get(item["key"])) for item in side_items] or None,
            )

        except Exception as exc:
            logger.error("Judge call failed: %s", exc)
            if strict:
                return JudgeResult(
                    passed=None,
                    raw_output=raw_output,
                    error=str(exc) or type(exc).__name__,
                    latency_s=None if latency is None else round(latency, 3),
                    raw_text=getattr(exc, "raw_response", None),
                )
            return JudgeResult(
                passed=False,
                error=str(exc),
            )

    def _parse_scores(
        self,
        raw_output: Dict,
        rubrics: List[RubricDef],
    ) -> List[JudgeScore]:
        """Extract per-rubric JudgeScore instances from raw LLM output.

        Two contracts are supported per rubric:

        * Dimensioned (rubric.dimensions set): the judge emits a bare
          per-dimension {reasoning, score}; OUR code computes the weighted
          composite score = sum(weight_i * score_i). The composite is the
          JudgeScore.score (SELECTION view) and the per-dimension
          {key,name,weight,reasoning,score} breakdown is preserved on
          JudgeScore.per_dimension (AUDIT view). See _score_dimensioned_rubric.
        * Legacy single-composite (rubric.dimensions None): looks for a score
          field by the <rubric_key><score_suffix> convention (with the
          normalized / substring fallbacks in _find_score_field).

        Args:
            raw_output: Parsed JSON dict from the LLM structured output.
            rubrics: The rubrics that were judged.

        Returns:
            List of JudgeScore instances, one per rubric.
        """
        scores = []
        if self.judge_config.strict:
            known = {dimension["key"] for rubric in rubrics for dimension in rubric.dimensions or []}
            extra = sorted(str(key) for key in raw_output if key not in known)
            if extra:
                # It said something the rubric has no place for, perhaps that the answer fails.
                raise ValueError(f"Judge reply has items the rubric does not: {', '.join(extra)}")
        feedback = raw_output.get(self.judge_config.feedback_field)
        suffix = self.judge_config.score_field_suffix

        for rubric in rubrics:
            if self.judge_config.strict:
                scores.append(self._score_strict(raw_output, rubric))
                continue

            if rubric.dimensions:
                scores.append(
                    self._score_dimensioned_rubric(raw_output, rubric, feedback)
                )
                continue

            # Legacy path: single <rubric_key>_score composite emitted by the LLM.
            score_field = self._find_score_field(raw_output, rubric.key, suffix)
            score_value = raw_output.get(score_field, 0.0) if score_field else 0.0

            # Clamp to 0.0-1.0
            score_value = max(0.0, min(1.0, float(score_value)))

            scores.append(
                JudgeScore(
                    rubric_key=rubric.key,
                    rubric_name=rubric.name,
                    score=score_value,
                    passed=score_value >= rubric.pass_threshold,
                    pass_threshold=rubric.pass_threshold,
                    feedback=feedback,
                )
            )

        return scores

    def check_strict(self, rubric: RubricDef) -> None:
        """Raise ValueError when a rubric cannot be judged with JudgeConfig.strict."""
        where = f"Rubric '{rubric.key}'"

        def fraction(value: Any, name: str) -> None:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{where} {name} must be a number from 0.0 to 1.0, got {value!r}")

        if not isinstance(rubric.judge_prompt, str) or not rubric.judge_prompt.strip():
            raise ValueError(f"{where} judge_prompt must be a non-empty text")
        if not rubric.dimensions:
            raise ValueError(f"{where} has no dimensions: list each one with a key, a name and a weight")
        self.schema_builder.build([rubric])
        for dimension in rubric.dimensions:
            name = dimension.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"{where} dimension '{dimension['key']}' needs a name: the label a person reads beside its score")
        def weight(value: Any, name: str) -> None:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{where} {name} must be a number, 0 or more, got {value!r}")

        for dimension in rubric.dimensions:
            if "weight" in dimension:
                weight(dimension["weight"], f"dimension '{dimension['key']}' weight")
        self._validate_dimension_weights(rubric)
        fraction(rubric.pass_threshold, "pass_threshold")
        gate = rubric.quality_gate
        if not gate:
            return
        unknown = sorted(set(gate) - {"floor_dims", "floor_threshold", "quality_weights"}) if isinstance(gate, dict) else [gate]
        if unknown:
            raise ValueError(f"{where} quality_gate has an unknown entry: {unknown[0]!r}")
        floors = gate.get("floor_dims") or []
        quality_weights = gate.get("quality_weights") or {}
        if not isinstance(floors, list) or not isinstance(quality_weights, dict):
            raise ValueError(f"{where} quality_gate needs a 'floor_dims' list and, optionally, a 'quality_weights' mapping")
        keys = {dimension["key"] for dimension in rubric.dimensions}
        for key in [*floors, *quality_weights]:
            if key not in keys:
                raise ValueError(f"{where} quality_gate names '{key}', which is not one of its dimensions")
        for key, value in quality_weights.items():
            weight(value, f"quality_gate.quality_weights '{key}'")
        if floors:
            fraction(gate.get("floor_threshold"), "quality_gate.floor_threshold")

    def _score_strict(self, raw_output: Dict, rubric: RubricDef) -> JudgeScore:
        """Score a rubric only when every dimension has a reason and a real score."""
        problems = []
        for dimension in rubric.dimensions or []:
            problems.extend(_entry_problems(dimension["key"], raw_output.get(dimension["key"])))
        if problems:
            raise ValueError(f"Judge reply for rubric '{rubric.key}' cannot be scored: {'; '.join(problems)}")
        result = self._score_dimensioned_rubric(raw_output, rubric, None)
        # Sums such as 0.35 * 0.7 + 0.65 * 0.7 can land a hair under 0.7.
        result.score = round(result.score, 9)
        gate = rubric.quality_gate or {}
        floors = gate.get("floor_dims") or []
        result.failed_floors = [
            item["key"] for item in result.per_dimension if item["key"] in floors and item["score"] < gate["floor_threshold"]
        ]
        result.passed = result.score >= rubric.pass_threshold and not result.failed_floors
        return result

    def _score_dimensioned_rubric(
        self,
        raw_output: Dict,
        rubric: RubricDef,
        feedback: Optional[str],
    ) -> JudgeScore:
        """Compute the weighted composite for a dimensioned rubric in OUR code.

        Reads each dimension's bare ``score`` from
        ``raw_output[dimension_key]['score']`` (clamped to 0.0-1.0), computes the
        weighted composite ``sum(weight_i * score_i)`` (also clamped), and
        preserves the per-dimension {key,name,weight,reasoning,score} breakdown on
        the returned JudgeScore.per_dimension for editorial/calibration audit.

        Weight handling per rubric authoring contract: weights MUST be present,
        numeric, and non-negative (a structural error raises ValueError, surfaced
        by judge() as a failed JudgeResult). The weight SUM is expected to be 1.0;
        a rubric that opts into ``weights_ratified: true`` raises on any drift
        beyond WEIGHT_SUM_TOLERANCE (the ratified rubrics are a stable contract),
        while a non-ratified (placeholder) rubric normalizes-and-warns so client
        sign-off can iterate on weights without breaking the run.

        Args:
            raw_output: Parsed JSON dict from the LLM structured output.
            rubric: The dimensioned rubric being scored.
            feedback: The shared overall_feedback string (or None).

        Returns:
            A single JudgeScore carrying the composite (score) plus the
            per_dimension audit breakdown.
        """
        weights = self._validate_dimension_weights(rubric)

        per_dimension = []
        composite = 0.0
        for dimension in rubric.dimensions:
            dim_key = dimension["key"]
            weight = weights[dim_key]
            dim_obj = raw_output.get(dim_key) or {}
            raw_score = dim_obj.get("score", 0.0) if isinstance(dim_obj, dict) else 0.0
            dim_score = max(0.0, min(1.0, float(raw_score)))
            reasoning = dim_obj.get("reasoning") if isinstance(dim_obj, dict) else None

            composite += weight * dim_score
            per_dimension.append(
                {
                    "key": dim_key,
                    "name": dimension.get("name", dim_key),
                    "weight": weight,
                    "reasoning": reasoning,
                    "score": dim_score,
                }
            )

        composite = max(0.0, min(1.0, composite))

        quality_gated_score = self._compute_quality_gated_score(rubric, per_dimension)

        return JudgeScore(
            rubric_key=rubric.key,
            rubric_name=rubric.name,
            score=composite,
            passed=composite >= rubric.pass_threshold,
            pass_threshold=rubric.pass_threshold,
            feedback=feedback,
            per_dimension=per_dimension,
            quality_gated_score=quality_gated_score,
        )

    def _compute_quality_gated_score(
        self,
        rubric: RubricDef,
        per_dimension: List[Dict[str, Any]],
    ) -> Optional[float]:
        """Compute the floors-as-gates "quality gated" composite, or None.

        This is a SECOND, optional selection composite that pulls the rubric's
        safety-floor dimensions OUT of the weighted score and treats them as hard
        gates instead. It is config-driven and fully generic: every domain-specific
        value (which dims are floors, the floor threshold, the quality weights)
        comes from ``rubric.quality_gate`` (loaded from the rubric YAML). When no
        quality_gate is configured this returns None and the default-off path is
        byte-identical (no gated stat is ever emitted downstream).

        Mechanism (architect-ratified, floors-as-gates / gate-not-weight):
          * If ANY configured floor dim scores < floor_threshold, the case is
            hard-eliminated: the gated composite is 0.0.
          * Otherwise the gated composite is the weighted sum over the configured
            NON-floor "quality" dimensions, using the renormalized quality_weights.

        FAIL-CLOSED contract: if a configured floor or quality dimension key is
        absent from the judge's per-dimension output, this raises ValueError rather
        than silently treating the missing dim as passing/zero. A missing floor dim
        must never silently pass the gate (it is a privacy/quality safety control),
        and a missing quality dim means a malformed config that must surface, not
        produce a quietly-wrong selection score. judge() converts the raise into a
        failed JudgeResult, so the candidate is not selected on a bad metric.

        Args:
            rubric: The dimensioned rubric (carries the optional quality_gate).
            per_dimension: The per-dimension breakdown already computed for this
                rubric (list of {key, name, weight, reasoning, score}).

        Returns:
            The gated composite (0.0-1.0), 0.0 on a floor breach, or None when the
            rubric has no quality_gate configured.

        Raises:
            ValueError: On a structurally invalid quality_gate config or a
                configured dimension key missing from per_dimension (fail-closed).
        """
        gate = rubric.quality_gate
        if not gate:
            return None
        if self.judge_config.strict and not gate.get("quality_weights"):
            return None  # floors only: _score_strict applies them

        floor_dims = gate.get("floor_dims") or []
        quality_weights = gate.get("quality_weights") or {}
        if not isinstance(floor_dims, list) or not isinstance(quality_weights, dict):
            raise ValueError(
                f"Rubric '{rubric.key}' quality_gate must define a 'floor_dims' list "
                f"and a 'quality_weights' mapping."
            )
        if not quality_weights:
            raise ValueError(
                f"Rubric '{rubric.key}' quality_gate.quality_weights is empty; "
                f"a gated composite needs at least one quality dimension."
            )
        try:
            floor_threshold = float(gate.get("floor_threshold", 0.0))
        except (TypeError, ValueError):
            raise ValueError(
                f"Rubric '{rubric.key}' quality_gate.floor_threshold is not numeric: "
                f"{gate.get('floor_threshold')!r}"
            )

        # Index the per-dimension scores the judge actually produced.
        scores_by_key = {dim["key"]: dim["score"] for dim in per_dimension}

        # FAIL-CLOSED: every configured floor dim must be present. A missing floor
        # dim must NOT silently pass the gate.
        for dim_key in floor_dims:
            if dim_key not in scores_by_key:
                raise ValueError(
                    f"Rubric '{rubric.key}' quality_gate floor dim '{dim_key}' is not "
                    f"in the judge's per-dimension output {sorted(scores_by_key)}; "
                    f"failing closed rather than treating it as passing."
                )
            if scores_by_key[dim_key] < floor_threshold:
                # Hard-eliminate: a floor breach zeroes the gated selection score.
                return 0.0

        # FAIL-CLOSED: every configured quality dim must be present too.
        gated = 0.0
        for dim_key, weight in quality_weights.items():
            if dim_key not in scores_by_key:
                raise ValueError(
                    f"Rubric '{rubric.key}' quality_gate quality dim '{dim_key}' is not "
                    f"in the judge's per-dimension output {sorted(scores_by_key)}."
                )
            gated += float(weight) * scores_by_key[dim_key]

        return max(0.0, min(1.0, gated))

    def _validate_dimension_weights(self, rubric: RubricDef) -> Dict[str, float]:
        """Validate dimension weights and return a {key: weight} map.

        Raises ValueError on structural errors (missing/duplicate keys, missing,
        non-numeric, or negative weights) for ANY rubric. For the weight SUM:
        a ``weights_ratified: true`` rubric raises on drift beyond
        WEIGHT_SUM_TOLERANCE; otherwise weights are normalized to sum to 1.0 with
        a warning (placeholder rubrics pending client sign-off).
        """
        weights: Dict[str, float] = {}
        for dimension in rubric.dimensions:
            key = dimension.get("key")
            if not key:
                raise ValueError(
                    f"Rubric '{rubric.key}' dimension missing 'key': {dimension!r}"
                )
            if key in weights:
                raise ValueError(
                    f"Rubric '{rubric.key}' has duplicate dimension key '{key}'"
                )
            if "weight" not in dimension:
                raise ValueError(
                    f"Rubric '{rubric.key}' dimension '{key}' missing 'weight'"
                )
            try:
                weight = float(dimension["weight"])
            except (TypeError, ValueError):
                raise ValueError(
                    f"Rubric '{rubric.key}' dimension '{key}' weight is not numeric: "
                    f"{dimension['weight']!r}"
                )
            if weight < 0:
                raise ValueError(
                    f"Rubric '{rubric.key}' dimension '{key}' weight is negative: "
                    f"{weight}"
                )
            weights[key] = weight

        if not weights:
            raise ValueError(f"Rubric '{rubric.key}' has no dimension weights")

        total = sum(weights.values())
        if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
            if rubric.weights_ratified:
                raise ValueError(
                    f"Rubric '{rubric.key}' ratified dimension weights sum to "
                    f"{total}, expected 1.0 (within {WEIGHT_SUM_TOLERANCE})"
                )
            if total <= 0:
                raise ValueError(
                    f"Rubric '{rubric.key}' dimension weights sum to {total}; "
                    f"cannot normalize"
                )
            logger.warning(
                "Rubric '%s' dimension weights sum to %s (expected 1.0); "
                "normalizing (placeholder rubric pending ratification).",
                rubric.key,
                total,
            )
            weights = {k: v / total for k, v in weights.items()}

        return weights

    def _find_score_field(
        self,
        raw_output: Dict,
        rubric_key: str,
        suffix: str,
    ) -> Optional[str]:
        """Find the score field name in the raw output for a given rubric.

        Tries these strategies in order:
        1. Exact match: rubric_key + suffix (e.g., "tool_call_quality_score")
        2. Normalized match: rubric_key without underscores + suffix
        3. Any field ending with suffix that contains the rubric key substring

        Args:
            raw_output: The raw LLM output dict.
            rubric_key: The rubric identifier.
            suffix: The score field suffix (e.g., "_score").

        Returns:
            The matching field name, or None if not found.
        """
        # Strategy 1: Exact convention
        exact_key = f"{rubric_key}{suffix}"
        if exact_key in raw_output:
            return exact_key

        # Strategy 2: Normalized (no underscores)
        normalized_key = f"{rubric_key.replace('_', '')}{suffix}"
        if normalized_key in raw_output:
            return normalized_key

        # Strategy 3: Substring match on score fields
        for field_name in raw_output:
            if field_name.endswith(suffix) and field_name != self.judge_config.feedback_field:
                # Check if rubric key parts appear in the field name
                key_parts = rubric_key.replace("_", "")
                field_normalized = field_name.replace("_", "").replace(suffix, "")
                if key_parts == field_normalized:
                    return field_name

        logger.warning(
            "Could not find score field for rubric '%s' in output keys: %s",
            rubric_key,
            list(raw_output.keys()),
        )
        return None
