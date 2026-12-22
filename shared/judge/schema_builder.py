"""Schema builder -- merge rubric output schemas into a combined JSON schema.

Location: shared/judge/schema_builder.py
Summary: Builds a single combined JSON Schema from multiple RubricDef
         output_schema definitions. The combined schema is passed to
         BaseLLMClient.structured_output() for the judge LLM call.
         Mirrors SynthChat's SchemaBuilder.build_combined_schema() but
         accepts typed RubricDef instances instead of raw dicts.
"""

import logging
from typing import Any, Dict, List

from .models import JudgeConfig, RubricDef

logger = logging.getLogger(__name__)


def dimension_schema(rubric_key: str, dimensions: Any, guidance: bool = False) -> Dict[str, Any]:
    """The reply schema for a dimensioned rubric: ``{"reasoning", "score"}`` per dimension.

    Reasoning comes first so the judge explains before it scores. ``guidance``
    adds a last field of that name.
    """
    if not isinstance(dimensions, list) or not all(
        isinstance(item, dict) and isinstance(item.get("key"), str) and item["key"].strip() for item in dimensions
    ):
        raise ValueError(f"Rubric '{rubric_key}' dimensions must be a list of entries with a 'key'")
    entry = {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
        "required": ["reasoning", "score"],
        "additionalProperties": False,
    }
    if guidance:
        entry["properties"]["guidance"] = {"type": "string"}
        entry["required"] = ["reasoning", "score", "guidance"]
    keys = [item["key"] for item in dimensions]
    return {
        "type": "object",
        "properties": {key: dict(entry) for key in keys},
        "required": list(dict.fromkeys(keys)),
        "additionalProperties": False,
    }


class SchemaBuilder:
    """Build combined JSON schema from multiple rubrics.

    Args:
        judge_config: Configuration controlling the feedback field name.
    """

    def __init__(self, judge_config: JudgeConfig):
        self.judge_config = judge_config

    @staticmethod
    def _build_strict(rubrics: List[RubricDef]) -> Dict:
        """Dimensions only: no composite and no feedback field for the judge to fill."""
        dimensions = [dimension for rubric in rubrics for dimension in rubric.dimensions or []]
        schema = dimension_schema(
            "+".join(rubric.key for rubric in rubrics), dimensions, guidance=any(rubric.guidance for rubric in rubrics)
        )
        if not dimensions or len(schema["properties"]) != len(dimensions):
            raise ValueError("strict judging needs rubrics with dimensions whose keys are all different")
        return schema

    def build(self, rubrics: List[RubricDef]) -> Dict:
        """Merge output_schema from all rubrics into one JSON schema.

        The combined schema includes:
        - All properties from each rubric's output_schema
        - All required fields from each rubric
        - A feedback field (name from JudgeConfig.feedback_field)

        Args:
            rubrics: List of RubricDef instances to combine.

        Returns:
            Combined JSON Schema dict suitable for
            BaseLLMClient.structured_output().
        """
        if self.judge_config.strict:
            return self._build_strict(rubrics)

        properties = {}
        required = []

        for rubric in rubrics:
            schema = rubric.output_schema

            # Merge properties from this rubric's schema (first definition wins)
            for prop_name, prop_def in schema.get("properties", {}).items():
                if prop_name in properties:
                    logger.warning(
                        "Schema property '%s' already defined by a previous rubric; "
                        "keeping first definition (from rubric '%s')",
                        prop_name,
                        rubric.key,
                    )
                else:
                    properties[prop_name] = prop_def

            # Collect required fields
            required.extend(schema.get("required", []))

        # Add the configurable feedback field
        feedback_field = self.judge_config.feedback_field
        properties[feedback_field] = {
            "type": "string",
            "description": "Combined explanation covering all rubric evaluations",
        }
        required.append(feedback_field)

        return {
            "type": "object",
            "properties": properties,
            # Deduplicate while PRESERVING first-seen order. list(set(...)) would
            # randomize the order of required fields, which scrambles the
            # reason-first-then-score field ordering the per-dimension contract
            # depends on (some structured-output providers honor property order).
            # dict.fromkeys is the order-preserving dedup idiom.
            "required": list(dict.fromkeys(required)),
            "additionalProperties": False,
        }
