"""SynthChat Generator - Stage-by-stage dataset generation.

Location: SynthChat/generator.py
Purpose: Creates synthetic training examples from scenario configs with integrated quality improvement
Usage: Called by run.py for "generate" mode

Architecture:
    Generates examples stage-by-stage (system → user → assistant)
    Each stage is validated/improved before proceeding to next
    Uses scenarios/*.yaml for generation templates
    Integrates with engine.py for quality control
"""

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Mapping, Sequence
from dataclasses import asdict, dataclass
from copy import deepcopy

from jsonschema import Draft202012Validator, SchemaError, ValidationError
from referencing import Registry

from shared.validation.parsing.configured_formats import build_wrapper_specs

from .utils.yaml_loader import load_yaml
from .utils.docs_loader import DocFile
from .engine import ImprovementEngine
from .input_snapshot import WorkflowInputSnapshot, reject_snapshot_client_override
from .task_derivation import DerivedTaskSpec, derive_task_spec
from .template_utils import (
    _deep_merge_dicts,
    _make_json_safe,
    _render_template_object,
    _task_context_template_vars,
    _user_generation_style_instructions,
)
from .targets import (
    _normalize_target_spec,
    _apply_stage_review_result,
)
from .tries import (
    OUTPUT_CHECK,
    THINKING_CHECK,
    HadFeedback,
    check_clean_worlds,
    run_tries,
    standing_instructions,
    try_settings,
    with_private_text,
)
from .tries_file import SavedEpisode, TriesFile
from .workspace.renderer import render_workspace_prompt
from shared.environments.history import parse_history
from shared.environments.proof import check_proof
from shared.environments.tool_loading import ToolLoadingConfig
from .schemas.environment_schema import (
    _build_canonical_environment_schema,
    _build_canonical_environment_generation_prompt,
)
from .schemas.tool_response_schema import (
    build_tool_response_schema,
    build_tool_generation_prompt,
    _resolve_allowed_tool_names,
    _resolve_context_defaults,
    resolve_wrapper_name,
)
from .labeling import (
    build_metadata_labels,
)
from .config.format_resolver import (
    load_tool_call_formats,
    load_workspace_formats,
    load_label_mappings,
    parse_tool_call_formats,
    parse_workspace_formats,
    parse_label_mappings,
    resolve_tool_call_format,
    resolve_workspace_format,
)
from .config.privacy import load_privacy_profiles, parse_privacy_profiles, resolve_privacy_settings
from .parsing import (
    stringify_assistant_message,
    parse_assistant_response,
    parse_json_object,
    normalize_generated_environment,
    _normalize_generated_assertion,
)
from .checks import PASS, check_command, checks_of, filled_checks, run_command_checks, weigh_checks
from .judge_rubrics import check_judge_rubrics, rubric_judges, rubric_source
from shared.judge_attempts import without_failed_attempts
from .llm.client_pool import LLMClientPool
from .llm.caller import call_llm, call_llm_structured
from .review import (
    run_stage_review,
    review_unjudged_steps,
    build_environment_generation_review_payload,
    run_configured_stage_judge,
    build_stage_judge_template_vars,
)
from .agentic.thinking import check_thinking
from .agentic.episode import (
    generate_agentic_episode,
    build_rubric_turn_vars,
    build_turn_judge,
    build_turn_judge_template_vars,
    synthchat_loop_response,
    validate_agentic_synthchat_response,
)
from shared.llm.factory import create_client  # noqa: F401 — re-exported for test monkeypatching

from .services.privacy_preprocess import PrivacyPreprocessor

try:
    from shared.environments import EnvironmentValidator
except ImportError:
    EnvironmentValidator = None

try:
    from shared.agentic_loop import run_environment_episode
    from Evaluator.schema_validator import validate_assistant_response
except ImportError:
    run_environment_episode = None
    validate_assistant_response = None


@dataclass
class GenerationResult:
    """Result from generating a single example."""
    example: Dict
    scenario_key: str
    iterations: int
    success: bool
    stage_failures: List[str]  # Stages that failed to pass


class ScenarioLoader:
    """Loads and manages scenario configurations."""

    def __init__(self, scenarios_dir: Path, *, documents=None, scenario_refs=None):
        """
        Initialize scenario loader.

        Args:
            scenarios_dir: Directory containing scenario YAML files
        """
        self.scenarios_dir = Path(scenarios_dir) if documents is None else None
        self.scenarios: Dict[str, Dict] = {}
        self._snapshot_mode = documents is not None
        if documents is None:
            self._load_all_scenarios()
        else:
            if (type(scenario_refs) is not tuple or not scenario_refs
                    or any(type(ref) is not str for ref in scenario_refs)
                    or len(set(scenario_refs)) != len(scenario_refs)):
                raise ValueError("Snapshot requires unique selected scenario references")
            definitions = {}
            for document in documents.values():
                items = document.get("scenarios")
                if type(items) is not dict:
                    raise ValueError("Snapshot scenario definitions are missing")
                for ref in scenario_refs:
                    if ref not in items:
                        continue
                    if ref in definitions:
                        raise ValueError("Selected snapshot scenario definition is ambiguous")
                    definitions[ref] = deepcopy(items[ref])
            if any(ref not in definitions for ref in scenario_refs):
                raise ValueError("Selected scenario is absent from snapshot")
            self.scenarios = {ref: definitions[ref] for ref in scenario_refs}

    def _load_all_scenarios(self):
        """Load all scenario files from scenarios directory."""
        for yaml_file in self.scenarios_dir.glob("*.yaml"):
            data = load_yaml(yaml_file)
            if "scenarios" in data:
                self.scenarios.update(data["scenarios"])

    def get_scenario(self, key: str) -> Optional[Dict]:
        """Get scenario by key."""
        value = self.scenarios.get(key)
        return deepcopy(value) if self._snapshot_mode else value

    def list_scenarios(self) -> List[str]:
        """List all available scenario keys."""
        return list(self.scenarios.keys())

    def get_scenarios_by_type(self, scenario_type: str) -> Dict[str, Dict]:
        """Get all scenarios of a specific type (tool, behavioral, destructive)."""
        return {
            key: scenario
            for key, scenario in self.scenarios.items()
            if scenario.get("type") == scenario_type
        }


class SynthChatGenerator:
    """
    Main generator - creates synthetic examples from scenarios.

    Responsibility: Orchestrate stage-by-stage generation with quality control.
    Each stage (system → user → assistant) is generated then improved before proceeding.
    """

    def __init__(
        self,
        config_dir: Path,
        scenarios_dir: Path,
        rubrics_dir: Path,
        llm_client,  # Generation LLM from shared.llm
        engine: Optional[ImprovementEngine] = None,
        environment_validator: Optional["EnvironmentValidator"] = None,
        enable_stage_validation: bool = True,
        logger=None,
        privacy_settings: Optional[Dict[str, Any]] = None,
        privacy_preprocessor_factory=None,
        *,
        input_snapshot: Optional[WorkflowInputSnapshot] = None,
        scenario_refs: Optional[Tuple[str, ...]] = None,
        tries_file: Optional[TriesFile] = None,
        answer_checker: Any = None,
    ):
        """
        Initialize generator.

        Args:
            config_dir: Path to config directory (settings.yaml, validation.yaml)
            scenarios_dir: Path to scenarios directory
            rubrics_dir: Path to rubrics directory
            llm_client: LLM client for generation (from shared.llm.create_client)
            engine: Improvement engine (optional, will create if None)
            environment_validator: Optional environment validator for runtime-backed
                tool execution checks.
            enable_stage_validation: Whether to validate each stage (default: True)
            logger: Logger instance (optional)
            privacy_settings: Optional privacy preprocess settings from settings.yaml / CLI.
            privacy_preprocessor_factory: Optional factory for test injection.
            input_snapshot: Optional admitted workflow inputs, without path fallback.
            scenario_refs: Exact requested definition IDs in snapshot mode; unrelated
                sibling definitions do not grant selection or execution authority.
            tries_file: Where finished tries are saved as they end. Needed by
                scenarios that allow more than one (final_judge.judge.tries).
        """
        self.tries_file = tries_file
        self._rubrics_dir = Path(rubrics_dir)
        if input_snapshot is not None:
            if type(input_snapshot) is not WorkflowInputSnapshot:
                raise TypeError("input_snapshot must be an exact WorkflowInputSnapshot")
            input_snapshot.validate_generation(scenario_refs, max_iterations=2 if enable_stage_validation else 1,
                privacy_settings=privacy_settings)
            if enable_stage_validation:
                input_snapshot.validate_improvement()
            if engine is not None and (getattr(engine, "input_snapshot", None) is not input_snapshot
                                       or getattr(engine, "llm_client", None) is not llm_client):
                raise ValueError("Generator and engine must consume the same snapshot and injected client")
        self.input_snapshot = input_snapshot
        self._snapshot_scenario_refs = scenario_refs if input_snapshot is not None else None
        self.config_dir = Path(config_dir)
        self.llm_client = llm_client
        self.logger = logger
        self.enable_stage_validation = enable_stage_validation
        self.environment_validator = environment_validator
        # The operator's command for final_judge.checks (shared.environments.answer_checker).
        self.answer_checker = answer_checker
        self.client_pool = LLMClientPool(llm_client, client_factory=create_client)
        self._llm_client_cache = self.client_pool._cache

        # Load scenario configurations
        self.scenario_loader = ScenarioLoader(scenarios_dir) if input_snapshot is None else ScenarioLoader(
            scenarios_dir, documents=input_snapshot.role_documents("scenario"), scenario_refs=scenario_refs)

        # Load config-driven format registries (tool calls, workspace, labels)
        self._privacy_settings = resolve_privacy_settings({"privacy_preprocess": privacy_settings or {}})
        if input_snapshot is None:
            self._tool_call_formats = load_tool_call_formats()
            self._workspace_formats = load_workspace_formats()
            self._label_mappings = load_label_mappings()
            self._privacy_profiles = load_privacy_profiles(self.config_dir / "privacy_profiles.yaml")
        else:
            self._tool_call_formats = parse_tool_call_formats(
                input_snapshot.document("registry", "registry:tool_call_formats"), require_complete=True)
            self._workspace_formats = parse_workspace_formats(
                input_snapshot.document("registry", "registry:workspace_formats"), require_complete=True)
            self._label_mappings = parse_label_mappings(
                input_snapshot.document("registry", "registry:label_mappings"), require_complete=True)
            self._privacy_profiles = parse_privacy_profiles(
                input_snapshot.document("privacy", "config:privacy_profiles"), require_complete=True
            ) if input_snapshot.has("privacy", "config:privacy_profiles") else {"profiles": {}}
            if self._privacy_settings.get("enabled") and not self._privacy_profiles["profiles"]:
                raise ValueError("Selected privacy processing requires snapshot profiles")
        self._privacy_preprocessor_factory = privacy_preprocessor_factory or PrivacyPreprocessor.from_registry
        self._wrapper_specs = (
            None if input_snapshot is None else build_wrapper_specs(self._tool_call_formats)
        )
        self._privacy_preprocessor_cache: Dict[str, PrivacyPreprocessor] = {}
        self._privacy_doc_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}

        # Rubric files that judges name (``rubric:`` in final_judge.judge or judge.in_loop).
        self._load_judge_rubric = rubric_source(rubrics_dir, input_snapshot)

        # Initialize or use provided improvement engine
        if engine is None and enable_stage_validation:
            # Create engine for stage validation
            # Use validation.yaml (formerly scope_config.yaml)
            validation_config = self.config_dir / "validation.yaml"
            self.engine = ImprovementEngine(
                llm_client=llm_client,
                rubrics_dir=rubrics_dir,
                config_path=validation_config,
                logger=logger,
                enable_interactions=True,
                input_snapshot=input_snapshot,
            )
        else:
            self.engine = engine

    def check_targets(self, targets: Dict[str, Any], shared_seed_spec: Optional[Dict[str, Any]] = None) -> None:
        """Check every selected scenario's config before the first model call.

        A bad scenario then stops the run at the start, not partway. Checked:
        judge rubrics, and for environments written in the scenario the
        ``tool_loading`` and ``history`` blocks and the final judge's checks. An environment that a model
        writes, or that needs a document or a shared seed, is checked when its
        turn comes, as before.
        """
        seeded = set((shared_seed_spec or {}).get("targets") or targets) if shared_seed_spec else set()
        for scenario_key in targets:
            scenario = self.scenario_loader.get_scenario(scenario_key)
            if not scenario:
                continue
            try:
                self._check_judge_rubrics(scenario)
                environment = scenario.get("environment")
                if scenario_key in seeded or self._resolve_environment_mode(scenario) in {"generated", "hybrid"}:
                    continue
                checks = checks_of(scenario)
                if checks:
                    self._check_needs_loop(scenario, loop_is_on=self._loop_is_on(environment))
                if not isinstance(environment, dict) or "{doc_" in json.dumps(environment, default=str):
                    continue
                task_context = _make_json_safe(
                    derive_task_spec(
                        scenario_key=scenario_key,
                        scenario=scenario,
                        environment_config=deepcopy(environment),
                        existing_task_context=deepcopy(scenario.get("task_context")),
                    ).task_context
                )
                template_vars = _task_context_template_vars(task_context)
                environment = _render_template_object(environment, template_vars, task_context)
                ToolLoadingConfig.from_environment_config(environment)
                parse_history(environment)
                if "{doc_" not in json.dumps(checks, default=str):
                    self._filled_checks(scenario, template_vars, task_context, environment)
            except ValueError as exc:
                raise ValueError(f"[{scenario_key}] {exc}") from exc

    def generate_batch(
        self,
        targets: Dict[str, Any],  # {scenario_key: count|target_spec}
        max_iterations: int = 3,
        randomize_params: bool = True,
        doc_context: Optional[DocFile] = None,
        on_result=None,
        shared_seed_spec: Optional[Dict[str, Any]] = None,
    ) -> List[GenerationResult]:
        """
        Generate a batch of examples from scenario targets.

        Args:
            targets: Dictionary mapping scenario keys to counts
            max_iterations: Max improvement iterations per stage
            randomize_params: Whether to randomize LLM parameters
            doc_context: Optional document context for template variables
                        Makes {doc_content} and {doc_path} available in prompts
            on_result: Optional callback invoked for each completed GenerationResult

        Returns:
            List of GenerationResult objects
        """
        results = []
        total = 0
        normalized_targets: List[Tuple[str, Dict[str, Any], Dict[str, int]]] = []

        shared_seed_targets = set((shared_seed_spec or {}).get("targets") or [])
        using_shared_seed = bool(shared_seed_spec)
        shared_seed_count = int((shared_seed_spec or {}).get("seed_count", 0) or 0)

        for scenario_key, raw_target in targets.items():
            scenario = self.scenario_loader.get_scenario(scenario_key)
            if not scenario:
                if self.logger:
                    self.logger.warning(f"Scenario not found: {scenario_key}")
                continue
            target_spec = _normalize_target_spec(raw_target)
            normalized_targets.append((scenario_key, scenario, target_spec))
            if using_shared_seed and (not shared_seed_targets or scenario_key in shared_seed_targets):
                total += shared_seed_count * target_spec["rollouts_per_seed"]
            else:
                total += target_spec["seed_count"] * target_spec["rollouts_per_seed"]

        self.check_targets(targets, shared_seed_spec)
        current = 0

        if using_shared_seed:
            shared_scenario_key = str(shared_seed_spec.get("scenario") or "").strip()
            shared_scenario = self.scenario_loader.get_scenario(shared_scenario_key)
            if not shared_scenario:
                raise ValueError(f"Shared seed scenario not found: {shared_scenario_key}")

            applicable_targets = [
                item
                for item in normalized_targets
                if not shared_seed_targets or item[0] in shared_seed_targets
            ]
            local_targets = [
                item
                for item in normalized_targets
                if shared_seed_targets and item[0] not in shared_seed_targets
            ]

            for shared_seed_index in range(shared_seed_count):
                shared_seed_id = f"{shared_scenario_key}:shared_seed:{shared_seed_index + 1}"
                shared_seed_bundle = self.prepare_seed_bundle(
                    scenario_key=shared_scenario_key,
                    seed_id=shared_seed_id,
                    scenario=shared_scenario,
                    randomize_params=randomize_params,
                    doc_context=doc_context,
                )

                for scenario_key, scenario, target_spec in applicable_targets:
                    if target_spec["seed_count"] not in {0, 1} and self.logger:
                        self.logger.warning(
                            f"Scenario '{scenario_key}' uses shared seed mode; ignoring seed_count={target_spec['seed_count']} "
                            "and reusing the pack-global shared seed instead."
                        )

                    for rollout_index in range(target_spec["rollouts_per_seed"]):
                        current += 1
                        if self.logger:
                            self.logger.info(
                                f"Generating {current}/{total}: {scenario_key} "
                                f"(shared seed {shared_seed_index + 1}/{shared_seed_count}, "
                                f"rollout {rollout_index + 1}/{target_spec['rollouts_per_seed']})"
                            )

                        result = self.generate_single(
                            scenario_key,
                            scenario,
                            max_iterations,
                            randomize_params,
                            doc_context,
                            seed_bundle=shared_seed_bundle,
                            rollout_metadata={
                                "seed_id": shared_seed_id,
                                "seed_index": shared_seed_index,
                                "seed_count": shared_seed_count,
                                "rollout_index": rollout_index,
                                "rollouts_per_seed": target_spec["rollouts_per_seed"],
                                "shared_seed_source": shared_scenario_key,
                                "shared_across_scenarios": True,
                            },
                        )
                        results.append(result)
                        if on_result is not None:
                            on_result(result)

            for scenario_key, scenario, target_spec in local_targets:
                seed_count = target_spec["seed_count"]
                rollouts_per_seed = target_spec["rollouts_per_seed"]

                for seed_index in range(seed_count):
                    seed_id = f"{scenario_key}:seed:{seed_index + 1}"
                    seed_bundle = self.prepare_seed_bundle(
                        scenario_key=scenario_key,
                        seed_id=seed_id,
                        scenario=scenario,
                        randomize_params=randomize_params,
                        doc_context=doc_context,
                    )

                    for rollout_index in range(rollouts_per_seed):
                        current += 1
                        if self.logger:
                            self.logger.info(
                                f"Generating {current}/{total}: {scenario_key} "
                                f"(seed {seed_index + 1}/{seed_count}, rollout {rollout_index + 1}/{rollouts_per_seed})"
                            )

                        result = self.generate_single(
                            scenario_key,
                            scenario,
                            max_iterations,
                            randomize_params,
                            doc_context,
                            seed_bundle=seed_bundle,
                            rollout_metadata={
                                "seed_id": seed_id,
                                "seed_index": seed_index,
                                "seed_count": seed_count,
                                "rollout_index": rollout_index,
                                "rollouts_per_seed": rollouts_per_seed,
                            },
                        )
                        results.append(result)
                        if on_result is not None:
                            on_result(result)

            return results

        for scenario_key, scenario, target_spec in normalized_targets:
            seed_count = target_spec["seed_count"]
            rollouts_per_seed = target_spec["rollouts_per_seed"]

            for seed_index in range(seed_count):
                seed_id = f"{scenario_key}:seed:{seed_index + 1}"
                seed_bundle = self.prepare_seed_bundle(
                    scenario_key=scenario_key,
                    seed_id=seed_id,
                    scenario=scenario,
                    randomize_params=randomize_params,
                    doc_context=doc_context,
                )

                for rollout_index in range(rollouts_per_seed):
                    current += 1
                    if self.logger:
                        self.logger.info(
                            f"Generating {current}/{total}: {scenario_key} "
                            f"(seed {seed_index + 1}/{seed_count}, rollout {rollout_index + 1}/{rollouts_per_seed})"
                        )

                    result = self.generate_single(
                        scenario_key,
                        scenario,
                        max_iterations,
                        randomize_params,
                        doc_context,
                        seed_bundle=seed_bundle,
                        rollout_metadata={
                            "seed_id": seed_id,
                            "seed_index": seed_index,
                            "seed_count": seed_count,
                            "rollout_index": rollout_index,
                            "rollouts_per_seed": rollouts_per_seed,
                        },
                    )
                    results.append(result)
                    if on_result is not None:
                        on_result(result)

        return results

    def prepare_seed_bundle(
        self,
        *,
        scenario_key: Optional[str] = None,
        seed_id: Optional[str] = None,
        scenario: Dict[str, Any],
        randomize_params: bool,
        doc_context: Optional[DocFile] = None,
    ) -> Dict[str, Any]:
        """Prepare a reusable environment/system-context seed for one or more rollouts."""
        self._validate_snapshot_selection(scenario_key, scenario)
        self._check_judge_rubrics(scenario)
        prompts = scenario.get("prompts", {})
        template_vars = {}
        doc_seed = self._resolve_doc_seed(scenario, doc_context)
        if doc_seed is not None:
            template_vars["doc_content"] = doc_seed["content"]
            template_vars["doc_path"] = doc_context.path

        def render_prompt(prompt: str) -> str:
            result = prompt
            for key, value in template_vars.items():
                result = result.replace(f"{{{key}}}", value)
            return result

        environment_mode = self._resolve_environment_mode(scenario)
        generated_environment = {}
        stage_reviews: Dict[str, Any] = {}
        seed_stage_failures: List[str] = []
        if environment_mode in {"generated", "hybrid"}:
            generation_cfg = scenario.get("environment_generation") or {}
            trace_label = ":".join(
                part for part in [scenario_key, "environment_generation", seed_id] if part
            ) or "environment_generation"
            if scenario_key:
                self._log_stage(
                    scenario_key,
                    "environment_generation",
                    "start",
                    extra=f"seed_id={seed_id}" if seed_id else "seed_prepare",
                )
            generated_environment = self._generate_environment_spec(
                scenario=scenario,
                render_prompt=render_prompt,
                randomize_params=randomize_params,
                trace_label=trace_label,
            )
            review = self._run_stage_review(
                stage_name="environment_generation",
                stage_config=generation_cfg,
                scenario_key=scenario_key or seed_id or "environment_generation",
                scenario=scenario,
                task_context={},
                payload=self._build_environment_generation_review_payload(
                    generated_environment=generated_environment,
                    seed_id=seed_id,
                ),
            )
            if review is not None:
                stage_reviews["environment_generation"] = review
                if review.get("passed") is False and review.get("enforce", True):
                    seed_stage_failures.append("environment_generation")
            if scenario_key:
                self._log_stage(
                    scenario_key,
                    "environment_generation",
                    "done",
                    extra=(
                        f"seed_id={seed_id} keys={sorted(generated_environment.keys())}"
                        if generated_environment
                        else f"seed_id={seed_id} empty"
                    ) if seed_id else (
                        f"keys={sorted(generated_environment.keys())}" if generated_environment else "empty"
                    ),
                )
        if generated_environment:
            template_vars["environment_json"] = json.dumps(generated_environment, indent=2)

        base_environment_config = scenario.get("environment")
        generated_environment_config = (
            generated_environment.get("environment") if environment_mode in {"generated", "hybrid"} else None
        )
        resolved_environment_config = _deep_merge_dicts(
            base_environment_config,
            generated_environment_config,
        )
        resolved_system_context = _deep_merge_dicts(
            scenario.get("system_context"),
            generated_environment.get("system_context"),
        )
        resolved_task_context = _make_json_safe(
            _deep_merge_dicts(
                scenario.get("task_context"),
                generated_environment.get("task_context"),
            )
        )
        return {
            "environment_mode": environment_mode,
            "generated_environment": generated_environment,
            "resolved_environment_config": resolved_environment_config,
            "resolved_system_context": resolved_system_context,
            "resolved_task_context": resolved_task_context,
            "template_vars": template_vars,
            "prompts": prompts,
            "stage_reviews": stage_reviews,
            "stage_failures": seed_stage_failures,
        }

    def generate_single(
        self,
        scenario_key: str,
        scenario: Dict,
        max_iterations: int,
        randomize_params: bool,
        doc_context: Optional[DocFile] = None,
        seed_bundle: Optional[Dict[str, Any]] = None,
        rollout_metadata: Optional[Dict[str, Any]] = None,
    ) -> GenerationResult:
        """
        Generate a single example through stage-by-stage pipeline.

        Pipeline (all stages config-driven via scenario.rubrics):
            1. Generate system prompt → validate with rubrics.system_prompt
            2. Generate user request → validate with rubrics.user
            3. Generate thinking (if rubrics.thinking specified) → validate
            4. Generate assistant response → validate with rubrics.response

        Args:
            scenario_key: Scenario identifier
            scenario: Scenario configuration
            max_iterations: Max improvement iterations per stage
            randomize_params: Whether to randomize LLM parameters
            doc_context: Optional document context for template variables

        Returns:
            GenerationResult with final example and metrics
        """
        self._validate_snapshot_selection(scenario_key, scenario, max_iterations=max_iterations)
        self._check_judge_rubrics(scenario)
        if self.tries_file is None and try_settings(scenario).total > 1:
            raise ValueError(
                f"[{scenario_key}] final_judge.judge.tries above 1 needs a file to save finished tries in: "
                "run it with `SynthChat.run generate`, or pass tries_file to SynthChatGenerator"
            )
        if seed_bundle is not None or self._resolve_environment_mode(scenario) not in {"generated", "hybrid"}:
            # Known before any model call, unless a model still has to write the environment.
            environment = _deep_merge_dicts((seed_bundle or {}).get("resolved_environment_config"), scenario.get("environment"))
            self._check_needs_loop(scenario, loop_is_on=self._loop_is_on(environment))
        prompts = scenario.get("prompts", {})
        # Get all rubrics from scenario config - fully config-driven
        scenario_rubrics = scenario.get("rubrics", {})
        doc_seed = self._resolve_doc_seed(scenario, doc_context)

        # Build template variables from doc context
        template_vars = {}
        if doc_seed is not None:
            template_vars["doc_content"] = doc_seed["content"]
            template_vars["doc_path"] = doc_context.path

        def render_prompt(prompt: str) -> str:
            """Render template variables in prompt."""
            result = prompt
            for key, value in template_vars.items():
                result = result.replace(f"{{{key}}}", value)
            return result

        example = {"conversations": []}
        stage_failures = []
        total_iterations = 0
        stage_reviews: Dict[str, Any] = {}
        if seed_bundle is not None:
            environment_mode = seed_bundle.get("environment_mode", self._resolve_environment_mode(scenario))
            generated_environment = deepcopy(seed_bundle.get("generated_environment") or {})
            resolved_environment_config = _deep_merge_dicts(
                deepcopy(seed_bundle.get("resolved_environment_config")),
                scenario.get("environment"),
            )
            resolved_system_context = _deep_merge_dicts(
                deepcopy(seed_bundle.get("resolved_system_context")),
                scenario.get("system_context"),
            )
            resolved_task_context = _deep_merge_dicts(
                deepcopy(seed_bundle.get("resolved_task_context")),
                scenario.get("task_context"),
            )
            for key, value in (seed_bundle.get("template_vars") or {}).items():
                template_vars[key] = value
            stage_reviews.update(deepcopy(seed_bundle.get("stage_reviews") or {}))
            stage_failures.extend(list(seed_bundle.get("stage_failures") or []))
        else:
            environment_mode = self._resolve_environment_mode(scenario)
            generated_environment = {}
            if environment_mode in {"generated", "hybrid"}:
                self._log_stage(scenario_key, "environment_generation", "start")
                generation_cfg = scenario.get("environment_generation") or {}
                generated_environment = self._generate_environment_spec(
                    scenario=scenario,
                    render_prompt=render_prompt,
                    randomize_params=randomize_params,
                    trace_label=f"{scenario_key}:environment_generation",
                )
                review = self._run_stage_review(
                    stage_name="environment_generation",
                    stage_config=generation_cfg,
                    scenario_key=scenario_key,
                    scenario=scenario,
                    task_context={},
                    payload=self._build_environment_generation_review_payload(
                        generated_environment=generated_environment,
                    ),
                )
                if review is not None:
                    stage_reviews["environment_generation"] = review
                    if review.get("passed") is False and review.get("enforce", True):
                        stage_failures.append("environment_generation")
                self._log_stage(
                    scenario_key,
                    "environment_generation",
                    "done",
                    extra=f"keys={sorted(generated_environment.keys())}" if generated_environment else "empty",
                )
            if generated_environment:
                template_vars["environment_json"] = json.dumps(generated_environment, indent=2)

            base_environment_config = scenario.get("environment")
            generated_environment_config = (
                generated_environment.get("environment") if environment_mode in {"generated", "hybrid"} else None
            )
            resolved_environment_config = _deep_merge_dicts(
                base_environment_config,
                generated_environment_config,
            )
            resolved_system_context = _deep_merge_dicts(
                scenario.get("system_context"),
                generated_environment.get("system_context"),
            )
            resolved_task_context = _deep_merge_dicts(
                scenario.get("task_context"),
                generated_environment.get("task_context"),
            )

        derived_task_spec = derive_task_spec(
            scenario_key=scenario_key,
            scenario=scenario,
            environment_config=resolved_environment_config or {},
            existing_task_context=resolved_task_context,
        )
        resolved_task_context = _make_json_safe(derived_task_spec.task_context)
        template_vars.update(_task_context_template_vars(resolved_task_context))
        resolved_environment_config = _render_template_object(
            resolved_environment_config,
            template_vars,
            resolved_task_context,
        )
        resolved_system_context = _render_template_object(
            resolved_system_context,
            template_vars,
            resolved_task_context,
        )
        # On-demand tool loading: the model-facing catalogue (loader, starting
        # tools with schemas, one line per group) is the {tool_catalogue}
        # template variable for the system prompt. Malformed config raises
        # ToolLoadingConfigError naming the bad key.
        tool_loading_config = ToolLoadingConfig.from_environment_config(resolved_environment_config)
        tool_catalogue = None
        if tool_loading_config is not None and tool_loading_config.tool_list_delivery:
            # delivery: tool_list carries the catalogue in the loader's
            # description inside the request's tool list, never in a prompt.
            if resolve_tool_call_format(scenario, self._tool_call_formats).get("wrapper_name"):
                raise ValueError(
                    f"[{scenario_key}] tool_loading delivery 'tool_list' needs a native tool_call_format "
                    "(no wrapper), for example tool_call_format: openai_native"
                )
        elif tool_loading_config is not None:
            tool_catalogue = tool_loading_config.render_catalogue()
        if tool_catalogue is not None:
            template_vars["tool_catalogue"] = tool_catalogue
        # Mid-conversation starts: check the scripted earlier turns before any
        # model call; the episode runner replays them (EnvironmentHistoryError).
        parse_history(resolved_environment_config)
        # Render a supplied prompt once, after the tool catalogue is available.
        # The proof and the assistant must see the same grounding facts. A
        # generated prompt is not available before the first model call.
        system_template = scenario.get("system_template")
        assistant_system_prompt = prompts.get("assistant_system")
        supplied_system = (
            render_prompt(assistant_system_prompt)
            if assistant_system_prompt and system_template != "mocked_workspace_vault"
            else ""
        )
        # A proof block must hold before any model call: the scripted
        # solution passes a "can" world and fails a "cannot" world exactly
        # where declared (ProofError otherwise).
        if self.environment_validator is not None:
            check_proof(self.environment_validator, resolved_environment_config, system_prompt=supplied_system)
            self._filled_checks(scenario, template_vars, resolved_task_context, resolved_environment_config)

        # Stage 1: Assistant's system prompt
        # Priority: assistant_system > system (legacy) > system: true (generate)
        system_enabled = scenario.get("system", True)

        if system_template == "mocked_workspace_vault":
            ws_format = resolve_workspace_format(scenario, self._workspace_formats)
            tcf = resolve_tool_call_format(scenario, self._tool_call_formats) if ws_format else None
            tool_schema = self.environment_validator.tool_schema if self.environment_validator else None
            # Apply tool_schema wrapper override to resolved tool_call_format
            if tcf and isinstance(tool_schema, dict):
                ts_wrapper = (tool_schema.get("tool_format") or {}).get("wrapper")
                if ts_wrapper and str(ts_wrapper).strip():
                    tcf = dict(tcf)
                    tcf["wrapper_name"] = str(ts_wrapper).strip()
            system_content = self._render_mocked_workspace_system_prompt(
                system_context=resolved_system_context or {},
                environment_config=resolved_environment_config or {},
                tool_schema=tool_schema,
                format_config=ws_format,
                tool_call_format=tcf,
            )
            example["conversations"].append({
                "role": "system",
                "content": system_content
            })
            review = self._run_stage_review(
                stage_name="system_generation",
                stage_config=scenario.get("system_generation"),
                scenario_key=scenario_key,
                scenario=scenario,
                task_context=resolved_task_context or {},
                payload={
                    "text": system_content,
                    "system_text": system_content,
                    "generated_environment": generated_environment,
                    "system_context": resolved_system_context or {},
                    "environment_config": resolved_environment_config or {},
                },
            )
            if review is not None:
                stage_reviews["system_generation"] = review
                if review.get("passed") is False and review.get("enforce", True):
                    stage_failures.append("system_generation")

        elif assistant_system_prompt:
            # New style: assistant_system in prompts (static template with vars)
            system_content = supplied_system
            example["conversations"].append({
                "role": "system",
                "content": system_content
            })
            review = self._run_stage_review(
                stage_name="system_generation",
                stage_config=scenario.get("system_generation"),
                scenario_key=scenario_key,
                scenario=scenario,
                task_context=resolved_task_context or {},
                payload={
                    "text": system_content,
                    "system_text": system_content,
                    "generated_environment": generated_environment,
                    "system_context": resolved_system_context or {},
                    "environment_config": resolved_environment_config or {},
                },
            )
            if review is not None:
                stage_reviews["system_generation"] = review
                if review.get("passed") is False and review.get("enforce", True):
                    stage_failures.append("system_generation")

        elif system_enabled and isinstance(system_enabled, bool):
            # Legacy: generate system prompt from "system" prompt
            system_prompt = render_prompt(prompts.get("system", ""))
            if system_prompt:
                self._log_stage(scenario_key, "system_prompt", "start")
                system_content = self._call_llm(
                    system_prompt,
                    randomize_params,
                    trace_label=f"{scenario_key}:system_prompt",
                )
                self._log_stage(scenario_key, "system_prompt", "done", extra=f"chars={len(system_content)}")

                example["conversations"].append({
                    "role": "system",
                    "content": system_content
                })
                review = self._run_stage_review(
                    stage_name="system_generation",
                    stage_config=scenario.get("system_generation"),
                    scenario_key=scenario_key,
                    scenario=scenario,
                    task_context=resolved_task_context or {},
                    payload={
                        "text": system_content,
                        "system_text": system_content,
                        "generated_environment": generated_environment,
                        "system_context": resolved_system_context or {},
                        "environment_config": resolved_environment_config or {},
                    },
                )
                if review is not None:
                    stage_reviews["system_generation"] = review
                    if review.get("passed") is False and review.get("enforce", True):
                        stage_failures.append("system_generation")

                # Validate/improve system stage (config-driven)
                system_rubrics = scenario_rubrics.get("system_prompt", [])
                if self.enable_stage_validation and system_rubrics:
                    improved, iterations, passed = self._improve_stage(
                        example,
                        stage="system_prompt",
                        rubrics=system_rubrics,
                        max_iterations=max_iterations
                    )
                    example = improved
                    total_iterations += iterations
                    if not passed:
                        stage_failures.append("system_prompt")

        elif isinstance(system_enabled, dict) and "template" in system_enabled:
            # Use fixed template file
            template_path = Path(system_enabled["template"])
            if template_path.exists():
                with open(template_path) as f:
                    system_content = render_prompt(f.read())
                example["conversations"].append({
                    "role": "system",
                    "content": system_content
                })
                review = self._run_stage_review(
                    stage_name="system_generation",
                    stage_config=scenario.get("system_generation"),
                    scenario_key=scenario_key,
                    scenario=scenario,
                    task_context=resolved_task_context or {},
                    payload={
                        "text": system_content,
                        "system_text": system_content,
                        "generated_environment": generated_environment,
                        "system_context": resolved_system_context or {},
                        "environment_config": resolved_environment_config or {},
                    },
                )
                if review is not None:
                    stage_reviews["system_generation"] = review
                    if review.get("passed") is False and review.get("enforce", True):
                        stage_failures.append("system_generation")

        system_message = next((msg for msg in example["conversations"] if msg.get("role") == "system"), None)
        if system_message is not None:
            review = self._run_stage_review(
                stage_name="system_generation",
                stage_config=scenario.get("system_generation"),
                scenario_key=scenario_key,
                scenario=scenario,
                task_context=resolved_task_context or {},
                payload={
                    "text": system_message.get("content") or "",
                    "system_text": system_message.get("content") or "",
                    "generated_environment": generated_environment,
                    "system_context": resolved_system_context or {},
                    "environment_config": resolved_environment_config or {},
                },
            )
            if review is not None:
                stage_reviews["system_generation"] = review
                if review.get("passed") is False and review.get("enforce", True) and "system_generation" not in stage_failures:
                    stage_failures.append("system_generation")

        if tool_catalogue is not None:
            system_text = next(
                (str(msg.get("content") or "") for msg in example["conversations"] if msg.get("role") == "system"),
                "",
            )
            if tool_catalogue not in system_text:
                # Without the catalogue the model cannot know what to load;
                # never emit such an episode as clean training data.
                if self.logger:
                    self.logger.warning(
                        f"[{scenario_key}] tool_loading is enabled but the system prompt does not contain "
                        "{tool_catalogue}; marking the example failed"
                    )
                if "tool_loading_catalogue" not in stage_failures:
                    stage_failures.append("tool_loading_catalogue")
        elif tool_loading_config is not None and tool_loading_config.tool_list_delivery:
            system_text = next(
                (str(msg.get("content") or "") for msg in example["conversations"] if msg.get("role") == "system"),
                "",
            )
            if "{tool_catalogue}" in system_text and "tool_loading_catalogue" not in stage_failures:
                # tool_list delivery keeps the catalogue out of the system prompt.
                stage_failures.append("tool_loading_catalogue")

        # Stage 2: User request
        # Check for user_system (persona) to guide user generation
        user_system_prompt = prompts.get("user_system", "")
        if user_system_prompt:
            user_system_prompt = render_prompt(user_system_prompt)

        user_prompt = render_prompt(prompts.get("user", ""))

        # Build context for user generation
        user_context_parts = []
        if user_system_prompt:
            user_context_parts.append(f"Your persona:\n{user_system_prompt}")
        # Add assistant's system context if present
        existing_context = self._build_user_context(example)
        if existing_context:
            user_context_parts.append(existing_context)
        user_context_parts.append(
            "Return only a natural user request in plain text. Do not output JSON, tool calls, code fences, parameter blobs, or internal instructions."
        )
        user_context_parts.extend(_user_generation_style_instructions(scenario))

        user_context = "\n\n".join(user_context_parts)
        user_stage_cfg = scenario.get("user_generation") if isinstance(scenario.get("user_generation"), dict) else {}
        self._log_stage(scenario_key, "user", "start")
        literal_user = prompts.get("user_text")
        if literal_user is not None:
            # A scripted person message, sent word for word: no model writes or rewrites it.
            if not isinstance(literal_user, str) or not literal_user.strip():
                raise ValueError(f"{scenario_key}: prompts.user_text must be a non-empty string")
            user_content = literal_user
            self._log_stage(scenario_key, "user", "done", extra=f"chars={len(user_content)} literal")
        else:
            user_content = self._call_llm(
                f"{user_context}\n\n{user_prompt}",
                randomize_params,
                trace_label=f"{scenario_key}:user",
                llm_clients=self._get_stage_llm_clients(user_stage_cfg),
                max_retries=int(user_stage_cfg.get("max_retries", 3) or 3),
            )
            self._log_stage(scenario_key, "user", "done", extra=f"chars={len(user_content)}")

        example["conversations"].append({
            "role": "user",
            "content": user_content
        })
        review = self._run_stage_review(
            stage_name="user_generation",
            stage_config=scenario.get("user_generation"),
            scenario_key=scenario_key,
            scenario=scenario,
            task_context=resolved_task_context or {},
            payload={
                "text": user_content,
                "user_text": user_content,
                "task_context": resolved_task_context or {},
                "allowed_tools": _resolve_allowed_tool_names(
                    scenario=scenario,
                    tool_schema=(self.environment_validator.tool_schema if self.environment_validator else None),
                ),
            },
        )
        _apply_stage_review_result(stage_failures, stage_reviews, "user_generation", review)

        # Validate/improve user stage (config-driven)
        user_rubrics = scenario_rubrics.get("user", [])
        if self.enable_stage_validation and user_rubrics:
            improved, iterations, passed = self._improve_stage(
                example,
                stage="user",
                rubrics=user_rubrics,
                max_iterations=max_iterations
            )
            example = improved
            total_iterations += iterations
            if not passed:
                stage_failures.append("user")

        latest_user_message = next(
            (msg for msg in reversed(example["conversations"]) if msg.get("role") == "user"),
            None,
        )
        if latest_user_message is not None:
            review = self._run_stage_review(
                stage_name="user_generation",
                stage_config=scenario.get("user_generation"),
                scenario_key=scenario_key,
                scenario=scenario,
                task_context=resolved_task_context or {},
                payload={
                    "text": latest_user_message.get("content") or "",
                    "user_text": latest_user_message.get("content") or "",
                    "task_context": resolved_task_context or {},
                    "allowed_tools": _resolve_allowed_tool_names(
                        scenario=scenario,
                        tool_schema=(self.environment_validator.tool_schema if self.environment_validator else None),
                    ),
                },
            )
            _apply_stage_review_result(stage_failures, stage_reviews, "user_generation", review)

        # Everything up to here is the job; everything after it is the answer.
        # A failed answer is generated again from this same point.
        job = {
            "scenario_key": scenario_key,
            "scenario": scenario,
            "example": example,
            "template_vars": template_vars,
            "user_content": user_content,
            "max_iterations": max_iterations,
            "randomize_params": randomize_params,
            "environment_mode": environment_mode,
            "generated_environment": generated_environment,
            "resolved_environment_config": resolved_environment_config,
            "resolved_system_context": resolved_system_context,
            "resolved_task_context": resolved_task_context,
            "derived_task_spec": derived_task_spec,
            "stage_failures": stage_failures,
            "stage_reviews": stage_reviews,
            "total_iterations": total_iterations,
            "rollout_metadata": rollout_metadata,
            "source_doc": None if doc_context is None else doc_context.path,
            "source_doc_privacy": (doc_seed or {}).get("privacy"),
        }
        settings = try_settings(scenario)
        if settings.total == 1:
            return self._generate_answer(**job)
        # The shared seed or a model may have added tools since the config was checked.
        check_clean_worlds(settings, resolved_environment_config, self.environment_validator)
        job["derived_task_spec"] = asdict(derived_task_spec)
        job["rubrics"] = self._rubric_hashes(scenario)
        # Always the form a resumed run would read back, so both do the same thing.
        episode = SavedEpisode(uuid.uuid4().hex, json.loads(json.dumps(_make_json_safe(job))))
        self.tries_file.write_job(episode.episode_id, episode.job)
        return self.continue_tries(episode)

    def continue_tries(self, episode: SavedEpisode) -> GenerationResult:
        """Do an episode's remaining tries, however many it already has on disk."""
        job = dict(episode.job)
        scenario = job["scenario"]
        self._check_judge_rubrics(scenario)
        started_with = job.pop("rubrics")
        for where, sha256 in self._rubric_hashes(scenario).items():
            if where not in started_with or sha256 != started_with[where]:
                raise ValueError(
                    f"[{job['scenario_key']}] the rubric of {where} changed since this example started: its "
                    "tries would be judged by different rules. Put the old rubric back to go on"
                )
        job["derived_task_spec"] = DerivedTaskSpec(**job["derived_task_spec"])
        example, iterations, stage_failures = run_tries(
            try_settings(scenario),
            episode=episode,
            tries_file=self.tries_file,
            generate=lambda feedback: self._generate_try(deepcopy(job), feedback),
        )
        return GenerationResult(
            example=example,
            scenario_key=job["scenario_key"],
            iterations=iterations,
            success=len(stage_failures) == 0,
            stage_failures=stage_failures,
        )

    def _generate_try(self, job: Dict[str, Any], private_text: Optional[str]) -> GenerationResult:
        """One try. One that had feedback stays out of the engine's interactions log."""
        interaction_logger = getattr(self.engine, "interaction_logger", None)
        if private_text is None or interaction_logger is None:
            return self._generate_answer(**job, private_text=private_text)
        with interaction_logger.paused():
            return self._generate_answer(**job, private_text=private_text)

    def _generate_answer(
        self,
        *,
        scenario_key: str,
        scenario: Dict[str, Any],
        example: Dict[str, Any],
        template_vars: Dict[str, str],
        user_content: str,
        max_iterations: int,
        randomize_params: bool,
        environment_mode: str,
        generated_environment: Dict[str, Any],
        resolved_environment_config: Optional[Dict[str, Any]],
        resolved_system_context: Optional[Dict[str, Any]],
        resolved_task_context: Optional[Dict[str, Any]],
        derived_task_spec: Any,
        stage_failures: List[str],
        stage_reviews: Dict[str, Any],
        total_iterations: int,
        rollout_metadata: Optional[Dict[str, Any]],
        source_doc: Optional[str],
        source_doc_privacy: Optional[Dict[str, Any]],
        private_text: Optional[str] = None,
    ) -> GenerationResult:
        """One try at the whole answer: thinking, response or episode, then the final review.

        ``private_text`` (a failed try as an example, with feedback) is for the
        generating model only: part of its instructions, never of the
        conversation or the trace. The final judge is told that there was one,
        so it can check that the answer does not show it, but not what it said.
        """
        prompts = scenario.get("prompts", {})
        scenario_rubrics = scenario.get("rubrics", {})

        def render_prompt(prompt: str) -> str:
            """Render template variables in prompt."""
            result = prompt
            for key, value in template_vars.items():
                result = result.replace(f"{{{key}}}", value)
            return result

        # Stage 3: Thinking (if rubrics.thinking specified)
        thinking_rubrics = scenario_rubrics.get("thinking", [])
        thinking_content = None
        thinking_prompt = ""

        if thinking_rubrics:
            # Generate thinking as separate stage
            thinking_prompt = render_prompt(prompts.get("thinking", ""))
            if thinking_prompt:
                thinking_context = self._build_assistant_context(example, scenario)
                self._log_stage(scenario_key, "thinking", "start")
                thinking_content = self._call_llm(
                    with_private_text(f"{thinking_context}\n\n{thinking_prompt}", private_text),
                    randomize_params,
                    trace_label=f"{scenario_key}:thinking",
                    llm_clients=self._get_stage_llm_clients(scenario.get("thinking_generation")),
                    max_retries=int(((scenario.get("thinking_generation") or {}).get("max_retries", 3)) or 3),
                )
                self._log_stage(
                    scenario_key,
                    "thinking",
                    "done",
                    extra=f"chars={len(thinking_content)}",
                )

                # Temporarily add thinking to example for validation
                # (will be combined with response later)
                temp_example = {**example, "thinking": thinking_content}

                if self.enable_stage_validation:
                    improved, iterations, passed = self._improve_stage(
                        temp_example,
                        stage="thinking",
                        rubrics=thinking_rubrics,
                        max_iterations=max_iterations
                    )
                    thinking_content = improved.get("thinking", thinking_content)
                    total_iterations += iterations
                    if not passed:
                        stage_failures.append("thinking")

        # Stage 4: Assistant response (text or tool)
        assistant_prompt = render_prompt(prompts.get("assistant", ""))
        loop_cfg = (
            resolved_environment_config.get("loop")
            if isinstance(resolved_environment_config, dict) and isinstance(resolved_environment_config.get("loop"), dict)
            else {}
        )
        use_agentic_loop = bool(
            self.environment_validator is not None
            and run_environment_episode is not None
            and validate_assistant_response is not None
            and loop_cfg.get("enabled")
        )

        if use_agentic_loop:
            assistant_msg, example, environment_trace = self._generate_agentic_episode(
                scenario_key=scenario_key,
                scenario=scenario,
                example=example,
                assistant_prompt=assistant_prompt,
                randomize_params=randomize_params,
                resolved_system_context=resolved_system_context or {},
                resolved_environment_config=resolved_environment_config or {},
                resolved_task_context=resolved_task_context or {},
                hard_requirements=derived_task_spec.hard_requirements,
                quality_rubric=derived_task_spec.quality_rubric,
                thinking_content=thinking_content,
                stage_failures=stage_failures,
                private_text=private_text,
                checks=self._filled_checks(scenario, template_vars, resolved_task_context, resolved_environment_config),
            )
            check_results = environment_trace.pop("checks")
        else:
            self._check_needs_loop(scenario, loop_is_on=False)
            check_results = []
            assistant_context = self._build_assistant_context(example, scenario)

            # Include thinking in context if it was generated
            if thinking_content:
                assistant_context = f"{assistant_context}\n\nYour thinking:\n{thinking_content}"

            self._log_stage(scenario_key, "assistant", "start")
            assistant_content = self._generate_assistant_response(
                scenario=scenario,
                system_context=resolved_system_context or {},
                assistant_context=assistant_context,
                assistant_prompt=with_private_text(assistant_prompt, private_text),
                randomize_params=randomize_params,
                trace_label=f"{scenario_key}:assistant",
            )
            self._log_stage(scenario_key, "assistant", "done", extra=f"chars={len(assistant_content)}")

            # Parse assistant response for tool calls
            assistant_msg = self._parse_assistant_response(assistant_content, scenario)

            # If thinking was generated separately, prepend it to content
            if thinking_content and assistant_msg.get("tool_calls"):
                # For tool calls, thinking goes in content field
                assistant_msg["content"] = f"<thinking>{thinking_content}</thinking>"

            example["conversations"].append(assistant_msg)
            review = self._run_stage_review(
                stage_name="assistant_generation",
                stage_config=scenario.get("assistant_generation"),
                scenario_key=scenario_key,
                scenario=scenario,
                task_context=resolved_task_context or {},
                payload={
                    "assistant_response": assistant_msg,
                    "assistant_response_json": json.dumps(_make_json_safe(assistant_msg), ensure_ascii=False, indent=2),
                    "text": self._stringify_assistant_message(assistant_msg),
                    "task_context": resolved_task_context or {},
                },
            )
            if review is not None:
                stage_reviews["assistant_generation"] = review
                if review.get("passed") is False and review.get("enforce", True):
                    stage_failures.append("assistant_generation")

        # Validate/improve response stage (config-driven)
        response_rubrics = scenario_rubrics.get("response", [])
        if self.enable_stage_validation and response_rubrics:
            improved, iterations, passed = self._improve_stage(
                example,
                stage="response",
                rubrics=response_rubrics,
                max_iterations=max_iterations,
                environment_config=resolved_environment_config,
            )
            example = improved
            total_iterations += iterations
            if not passed:
                stage_failures.append("response")

        # Add metadata
        environment_trace = locals().get("environment_trace")
        # A repair below replaces this record. What the in-loop judge said, or
        # failed to say, about the episode still holds.
        in_loop_trace = (environment_trace or {}).get("judge_trace")
        if self.environment_validator is not None and environment_trace is None:
            try:
                assistant_msg = next(
                    (msg for msg in reversed(example["conversations"]) if msg.get("role") == "assistant"),
                    assistant_msg,
                )
                system_prompt_text = ""
                for msg in example["conversations"]:
                    if msg.get("role") == "system":
                        system_prompt_text = msg.get("content") or ""
                        break
                expected_tools = scenario.get("expected_tools")
                if not expected_tools and scenario.get("tool"):
                    expected_tools = [scenario.get("tool")]
                env_result = self.environment_validator.validate_response(
                    system_prompt=system_prompt_text,
                    response=assistant_msg,
                    environment_config=resolved_environment_config,
                    expected_tools=expected_tools,
                )
                environment_trace = env_result.to_dict()
                if not env_result.passed:
                    stage_failures.append("environment")
            except Exception as exc:
                if self.input_snapshot is not None:
                    raise
                stage_failures.append("environment")
                environment_trace = {
                    "passed": False,
                    "issues": [{"level": "error", "message": f"Environment validation failed: {exc}"}],
                    "executed_tools": [],
                }

        if (
            self.environment_validator is not None
            and self.enable_stage_validation
            and response_rubrics
            and isinstance(environment_trace, dict)
            and environment_trace.get("passed") is False
        ):
            stage_failures = [failure for failure in stage_failures if failure != "response"]
            response_retry_passed = False

            for _ in range(max_iterations):
                issue_messages = [
                    str(issue.get("message") or "").strip()
                    for issue in (environment_trace.get("issues") or [])
                    if isinstance(issue, dict) and str(issue.get("message") or "").strip()
                ]
                prompt_context = {
                    "environment_result": without_failed_attempts(environment_trace),
                    "environment_passed": False,
                    "environment_issue_summary": "\n".join(f"- {message}" for message in issue_messages),
                }
                improved, iterations, _ = self._improve_stage(
                    example,
                    stage="response",
                    rubrics=response_rubrics,
                    max_iterations=1,
                    prompt_context=prompt_context,
                    environment_config=resolved_environment_config,
                )
                example = improved
                total_iterations += iterations

                try:
                    assistant_msg = next(
                        (msg for msg in reversed(example["conversations"]) if msg.get("role") == "assistant"),
                        assistant_msg,
                    )
                    system_prompt_text = ""
                    for msg in example["conversations"]:
                        if msg.get("role") == "system":
                            system_prompt_text = msg.get("content") or ""
                            break
                    expected_tools = scenario.get("expected_tools")
                    if not expected_tools and scenario.get("tool"):
                        expected_tools = [scenario.get("tool")]
                    env_result = self.environment_validator.validate_response(
                        system_prompt=system_prompt_text,
                        response=assistant_msg,
                        environment_config=resolved_environment_config,
                        expected_tools=expected_tools,
                    )
                    environment_trace = env_result.to_dict()
                    if env_result.passed:
                        response_retry_passed = True
                        break
                except Exception as exc:
                    if self.input_snapshot is not None:
                        raise
                    environment_trace = {
                        "passed": False,
                        "issues": [{"level": "error", "message": f"Environment validation failed after improvement: {exc}"}],
                        "executed_tools": [],
                    }
                    break

            stage_failures = [failure for failure in stage_failures if failure != "environment"]
            if not bool(environment_trace.get("passed")):
                stage_failures.append("environment")
            if not response_retry_passed and "response" not in stage_failures:
                stage_failures.append("response")

        example["metadata"] = {
            "scenario": scenario_key,
            "category": scenario_key,
            "type": scenario.get("type", "unknown"),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "environment_mode": environment_mode,
        }
        if rollout_metadata:
            example["metadata"]["environment_seed"] = dict(rollout_metadata)
        if generated_environment:
            example["metadata"]["generated_environment"] = generated_environment
        if resolved_environment_config:
            example["metadata"]["resolved_environment_config"] = _make_json_safe(
                resolved_environment_config
            )
        if resolved_task_context:
            example["metadata"]["task_context"] = resolved_task_context
        if derived_task_spec.hard_requirements:
            example["metadata"]["hard_requirements"] = derived_task_spec.hard_requirements
        if derived_task_spec.quality_rubric:
            example["metadata"]["quality_rubric"] = derived_task_spec.quality_rubric
        if derived_task_spec.derivation_summary:
            example["metadata"]["derivation_summary"] = derived_task_spec.derivation_summary
        if environment_trace is not None:
            example["metadata"]["environment"] = environment_trace
            if isinstance(in_loop_trace, list):
                example["metadata"]["judge"] = {
                    "in_loop": True,
                    "trace": in_loop_trace,
                    "feedback_visible_to_model": bool(
                        ((scenario.get("judge") or {}).get("in_loop") or {}).get("feedback_visible_to_model", False)
                    ),
                }
        check_results = run_command_checks(
            scenario,
            self.answer_checker,
            check_results,
            scenario_key=scenario_key,
            episode_id=(environment_trace or {}).get("episode_id"),
            example=example,
            logger=self.logger,
        )
        final_review = self._run_stage_review(
            stage_name="final",
            stage_config=scenario.get("final_judge"),
            had_feedback=None if private_text is None else HadFeedback(
                settings=try_settings(scenario),
                conversation=tuple(example.get("conversations") or []),
                instructions=standing_instructions(scenario, assistant_prompt, thinking_prompt),
            ),
            checks=check_results,
            scenario_key=scenario_key,
            scenario=scenario,
            task_context=resolved_task_context or {},
            payload={
                "user_text": user_content,
                "assistant_response": assistant_msg,
                "assistant_response_json": json.dumps(_make_json_safe(assistant_msg), ensure_ascii=False, indent=2),
                "environment_result": without_failed_attempts(environment_trace) or {},
                "environment_passed": bool((environment_trace or {}).get("passed")) if environment_trace is not None else None,
                "final_text_required": (environment_trace or {}).get("final_text_required") if isinstance(environment_trace, dict) else None,
                "final_text_satisfied": (environment_trace or {}).get("final_text_satisfied") if isinstance(environment_trace, dict) else None,
                "conversation_trace": example.get("conversation_trace") or [],
                "task_context": resolved_task_context or {},
                "hard_requirements": derived_task_spec.hard_requirements,
                "quality_rubric": derived_task_spec.quality_rubric,
            },
        )
        if final_review is not None:
            stage_reviews["final"] = final_review
            # ``enforce: false`` lets the judge's fail through, never a check that failed or could not run.
            checks_hold = all(check["result"] == PASS for check in final_review.get("checks") or [])
            if final_review.get("passed") is False and (final_review.get("enforce", True) or not checks_hold):
                stage_failures.append("final")
        unjudged_steps = review_unjudged_steps(in_loop_trace)
        if unjudged_steps is not None:
            stage_reviews["judge_in_loop"] = unjudged_steps
        # Without a verdict nothing passes, not even where ``enforce: false`` lets a fail through.
        stage_failures.extend(
            stage for stage, review in stage_reviews.items() if review.get("unjudged") and stage not in stage_failures
        )
        example, output_privacy = self._sanitize_generated_output(
            scenario_key=scenario_key,
            scenario=scenario,
            example=example,
            checks=(stage_reviews.get("final") or {}).get("checks") or [],
        )
        if source_doc is not None:
            example["metadata"]["source_doc"] = source_doc
        if source_doc_privacy is not None:
            example["metadata"]["source_doc_privacy"] = source_doc_privacy
        if output_privacy is not None:
            example["metadata"]["generated_output_privacy"] = output_privacy
        if stage_reviews:
            example["metadata"]["stage_reviews"] = stage_reviews
        combined_privacy = self._merge_privacy_traces(
            source_doc_privacy,
            output_privacy,
        )
        example["metadata"]["labels"] = self._build_metadata_labels(
            scenario_key=scenario_key,
            scenario=scenario,
            environment_mode=environment_mode,
            stage_failures=stage_failures,
            environment_trace=environment_trace,
            generated_environment=generated_environment,
            privacy_trace=combined_privacy,
        )

        return GenerationResult(
            example=example,
            scenario_key=scenario_key,
            iterations=total_iterations,
            success=len(stage_failures) == 0,
            stage_failures=stage_failures
        )

    def _run_stage_review(
        self,
        *,
        stage_name: str,
        stage_config: Optional[Dict[str, Any]],
        scenario_key: str,
        scenario: Dict[str, Any],
        task_context: Dict[str, Any],
        payload: Dict[str, Any],
        had_feedback: Optional[HadFeedback] = None,
        checks: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        review = run_stage_review(
            stage_name=stage_name,
            stage_config=stage_config,
            scenario_key=scenario_key,
            scenario=scenario,
            task_context=task_context,
            payload=payload,
            llm_client=self.llm_client,
            get_stage_llm_clients=self._get_stage_llm_clients,
            logger=self.logger,
            load_rubric=self._load_judge_rubric,
            had_feedback=had_feedback,
        )
        return weigh_checks(review, checks or [], stage_config)

    def _rubric_hashes(self, scenario: Dict[str, Any]) -> Dict[str, Optional[str]]:
        """The hash of every rubric this scenario names, by its place in the config.

        Those are the judges' rubrics and the ones under ``rubrics:``, which
        judge and rewrite a stage. None for a file that is not there.
        """
        hashes: Dict[str, Optional[str]] = {
            where: self._load_judge_rubric(config["rubric"]).sha256 for where, config in rubric_judges(scenario)
        }
        for stage, names in (scenario.get("rubrics") or {}).items():
            for name in names or []:
                path = self._rubrics_dir / f"{name}.yaml"
                raw = path.read_bytes().replace(b"\r\n", b"\n") if path.is_file() else None
                hashes[f"rubrics.{stage} ({name})"] = None if raw is None else hashlib.sha256(raw).hexdigest()
        return hashes

    def scenario_edited(self, episode: SavedEpisode) -> bool:
        """Whether the scenario file differs from what an interrupted example started with."""
        current = self.scenario_loader.get_scenario(episode.job["scenario_key"])
        return json.loads(json.dumps(_make_json_safe(current))) != episode.job["scenario"]

    def _loop_is_on(self, environment: Any) -> bool:
        loop = environment.get("loop") if isinstance(environment, dict) else None
        return self.environment_validator is not None and isinstance(loop, dict) and bool(loop.get("enabled"))

    def _filled_checks(
        self,
        scenario: Dict[str, Any],
        template_vars: Mapping[str, str],
        task_context: Optional[Dict[str, Any]],
        environment_config: Optional[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        return filled_checks(
            scenario,
            template_vars=template_vars,
            task_context=task_context,
            environment_config=environment_config,
            tool_schema=None if self.environment_validator is None else self.environment_validator.tool_schema,
        )

    @staticmethod
    def _check_needs_loop(scenario: Dict[str, Any], *, loop_is_on: bool) -> None:
        if loop_is_on:
            return
        if any("assertion" in check for check in checks_of(scenario)):
            raise ValueError(
                "final_judge.checks with an assertion look at a finished tool loop, and the loop is off: set "
                "environment.loop.enabled: true and use an environment backend (--env-backend), or remove them"
            )
        for where, config in rubric_judges(scenario):
            if where == "judge.in_loop" and config.get("enabled", True):
                raise ValueError(
                    "judge.in_loop.rubric judges the steps of the tool loop, and the loop is off: set "
                    "environment.loop.enabled: true and use an environment backend (--env-backend), or remove the judge"
                )

    def _check_judge_rubrics(self, scenario: Dict[str, Any]) -> None:
        """Fail before any model call when a judge names a rubric it cannot use, or bad tries or checks."""
        check_command(scenario, self.answer_checker)
        settings = try_settings(scenario)
        check_clean_worlds(
            settings,
            scenario.get("environment"),
            self.environment_validator,
            model_written=self._resolve_environment_mode(scenario) in {"generated", "hybrid"},
        )
        turn_vars = build_turn_judge_template_vars(
            scenario_key="", scenario={}, assistant_prompt="", system_context={}, task_context={},
            hard_requirements=[], quality_rubric=[], turn_payload={},
        )
        check_judge_rubrics(
            scenario,
            self._load_judge_rubric,
            stage_variables=list(
                build_stage_judge_template_vars(stage_name="", scenario_key="", scenario={}, task_context={}, payload={})
            ),
            turn_variables=list(build_rubric_turn_vars(turn_vars, {})),
        )
        if settings.total > 1 and settings.feedback:
            rubric = self._load_judge_rubric(scenario["final_judge"]["judge"]["rubric"])
            taken = {dimension["key"] for dimension in rubric.dimensions or []} & {OUTPUT_CHECK, THINKING_CHECK}
            if taken:
                raise ValueError(
                    f"rubric '{rubric.key}' has an item '{sorted(taken)[0]}', a name that is used for answers that had "
                    "feedback. Rename it; to reword that check, use final_judge.judge.feedback_checks"
                )
        check_thinking(scenario, self._get_stage_llm_clients)

    def _build_environment_generation_review_payload(
        self,
        *,
        generated_environment: Dict[str, Any],
        seed_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return build_environment_generation_review_payload(
            generated_environment=generated_environment,
            seed_id=seed_id,
        )

    def _validate_snapshot_selection(self, scenario_key, scenario, *, max_iterations=1):
        if self.input_snapshot is not None:
            if scenario_key not in self._snapshot_scenario_refs:
                raise ValueError("Scenario is outside the selected snapshot targets")
            selected = self.input_snapshot.validate_generation((scenario_key,), max_iterations=max_iterations,
                privacy_settings=self._privacy_settings)
            if selected[scenario_key] != scenario:
                raise ValueError("Generation scenario differs from selected snapshot input")


    def _get_stage_llm_clients(self, stage_config: Optional[Dict[str, Any]]) -> List[Any]:
        if self.input_snapshot is not None:
            reject_snapshot_client_override(stage_config)
            return [self.llm_client]
        return self.client_pool.get_stage_clients(stage_config)

    def _normalize_stage_llm_spec(self, value: Any) -> Optional[Dict[str, Any]]:
        return LLMClientPool.normalize_stage_spec(value)

    def _get_or_create_llm_client(self, spec: Dict[str, Any]):
        if self.input_snapshot is not None:
            reject_snapshot_client_override(spec)
            return self.llm_client
        return self.client_pool.get_or_create(spec)

    def _run_configured_stage_judge(
        self,
        *,
        stage_name: str,
        judge_config: Optional[Dict[str, Any]],
        scenario_key: str,
        scenario: Dict[str, Any],
        task_context: Dict[str, Any],
        payload: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        return run_configured_stage_judge(
            stage_name=stage_name,
            judge_config=judge_config,
            scenario_key=scenario_key,
            scenario=scenario,
            task_context=task_context,
            payload=payload,
            llm_client=self.llm_client,
            get_stage_llm_clients=self._get_stage_llm_clients,
            load_rubric=self._load_judge_rubric,
        )

    def _build_stage_judge_template_vars(
        self,
        *,
        stage_name: str,
        scenario_key: str,
        scenario: Dict[str, Any],
        task_context: Dict[str, Any],
        payload: Dict[str, Any],
    ) -> Dict[str, str]:
        return build_stage_judge_template_vars(
            stage_name=stage_name,
            scenario_key=scenario_key,
            scenario=scenario,
            task_context=task_context,
            payload=payload,
        )

    def _generate_agentic_episode(
        self,
        *,
        scenario_key: str,
        scenario: Dict[str, Any],
        example: Dict[str, Any],
        assistant_prompt: str,
        randomize_params: bool,
        resolved_system_context: Dict[str, Any],
        resolved_environment_config: Dict[str, Any],
        resolved_task_context: Dict[str, Any],
        hard_requirements: List[Dict[str, Any]],
        quality_rubric: List[str],
        thinking_content: Optional[str],
        stage_failures: List[str],
        private_text: Optional[str] = None,
        checks: Sequence[Mapping[str, Any]] = (),
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]:
        """Generate a multi-turn agentic rollout using the shared episode runner."""
        return generate_agentic_episode(
            scenario_key=scenario_key,
            scenario=scenario,
            example=example,
            assistant_prompt=assistant_prompt,
            randomize_params=randomize_params,
            resolved_system_context=resolved_system_context,
            resolved_environment_config=resolved_environment_config,
            resolved_task_context=resolved_task_context,
            hard_requirements=hard_requirements,
            quality_rubric=quality_rubric,
            thinking_content=thinking_content,
            stage_failures=stage_failures,
            environment_validator=self.environment_validator,
            llm_client=self.llm_client,
            get_stage_llm_clients=self._get_stage_llm_clients,
            log_stage=self._log_stage,
            build_loop_assistant_context=self._build_loop_assistant_context,
            generate_assistant_response=self._generate_assistant_response,
            parse_response=self._parse_assistant_response,
            stringify_response=self._stringify_assistant_message,
            resolve_tool_response_contract=self._resolve_tool_response_contract,
            call_llm_structured=self._call_llm_structured,
            logger=self.logger,
            load_rubric=self._load_judge_rubric,
            private_text=private_text,
            checks=checks,
        )

    def _build_turn_judge(
        self,
        *,
        scenario_key: str,
        scenario: Dict[str, Any],
        assistant_prompt: str,
        system_context: Dict[str, Any],
        task_context: Dict[str, Any],
        hard_requirements: List[Dict[str, Any]],
        quality_rubric: List[str],
        judge_config: Dict[str, Any],
    ):
        return build_turn_judge(
            scenario_key=scenario_key,
            scenario=scenario,
            assistant_prompt=assistant_prompt,
            system_context=system_context,
            task_context=task_context,
            hard_requirements=hard_requirements,
            quality_rubric=quality_rubric,
            judge_config=judge_config,
            llm_client=self.llm_client,
            get_stage_llm_clients=self._get_stage_llm_clients,
            logger=self.logger,
            load_rubric=self._load_judge_rubric,
        )

    def _build_turn_judge_template_vars(
        self,
        *,
        scenario_key: str,
        scenario: Dict[str, Any],
        assistant_prompt: str,
        system_context: Dict[str, Any],
        task_context: Dict[str, Any],
        hard_requirements: List[Dict[str, Any]],
        quality_rubric: List[str],
        turn_payload: Dict[str, Any],
    ) -> Dict[str, str]:
        return build_turn_judge_template_vars(
            scenario_key=scenario_key,
            scenario=scenario,
            assistant_prompt=assistant_prompt,
            system_context=system_context,
            task_context=task_context,
            hard_requirements=hard_requirements,
            quality_rubric=quality_rubric,
            turn_payload=turn_payload,
        )

    def _resolve_environment_mode(self, scenario: Dict[str, Any]) -> str:
        """Resolve how environment data should be sourced for this scenario."""
        configured_mode = str(scenario.get("environment_mode") or "").strip().lower()
        if configured_mode in {"provided", "generated", "hybrid"}:
            return configured_mode

        has_generation = bool(scenario.get("environment_generation") or scenario.get("prompts", {}).get("environment"))
        has_base_environment = bool(scenario.get("environment"))
        if has_generation and has_base_environment:
            return "hybrid"
        if has_generation:
            return "generated"
        return "provided"

    def _generate_environment_spec(
        self,
        scenario: Dict,
        render_prompt,
        randomize_params: bool,
        trace_label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate structured environment/system-context data before other stages."""
        prompts = scenario.get("prompts", {})
        generation_cfg = scenario.get("environment_generation") or {}
        environment_prompt = generation_cfg.get("prompt") or prompts.get("environment")
        if not environment_prompt:
            return {}

        environment_system = generation_cfg.get("system") or prompts.get("environment_system")
        user_prompt = render_prompt(str(environment_prompt))
        system_prompt = render_prompt(str(environment_system)) if environment_system else None
        schema = generation_cfg.get("schema")
        max_tokens = generation_cfg.get("max_tokens")
        validator = None
        strict = generation_cfg.get("response_format") == "json_schema"
        if isinstance(schema, Mapping):
            schema = dict(schema)
            try:
                Draft202012Validator.check_schema(schema)
            except SchemaError as exc:
                raise ValueError(f"Invalid environment_generation.schema: {exc.message}") from exc
            # Resolve local definitions without fetching remote references.
            validator = Draft202012Validator(schema, registry=Registry())
        elif str(schema or "").strip() == "canonical_environment":
            user_prompt = _build_canonical_environment_generation_prompt(user_prompt)
            schema = _build_canonical_environment_schema()
        elif strict:
            raise ValueError("response_format json_schema requires an environment_generation.schema")
        else:
            schema = None

        if schema is not None:
            parsed = self._call_llm_structured(
                prompt=user_prompt,
                schema=schema,
                enforce_schema=strict,
                randomize=randomize_params,
                system_prompt=system_prompt,
                trace_label=trace_label,
                max_tokens=max_tokens,
                llm_clients=self._get_stage_llm_clients(generation_cfg),
                max_retries=int(generation_cfg.get("max_retries", 3) or 3),
            )
        else:
            prompt_parts = []
            if system_prompt:
                prompt_parts.append(system_prompt)
            prompt_parts.append(user_prompt)
            raw = self._call_llm(
                "\n\n".join(part for part in prompt_parts if part),
                randomize_params,
                trace_label=trace_label,
                max_tokens=max_tokens,
                llm_clients=self._get_stage_llm_clients(generation_cfg),
                max_retries=int(generation_cfg.get("max_retries", 3) or 3),
            )
            parsed = self._parse_json_object(raw)

        if validator is not None:
            try:
                validator.validate(parsed)
            except ValidationError as exc:
                raise ValueError("Generated environment does not match environment_generation.schema") from exc
        if not isinstance(parsed, dict):
            return {}
        return self._normalize_generated_environment(parsed)

    def _resolve_tool_response_contract(
        self,
        scenario: Dict[str, Any],
        system_context: Dict[str, Any],
        callable_tools: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Resolve the tool-call format, allowed tools and response schema for a scenario.

        ``callable_tools`` (tool-loading episodes) replaces the scenario's
        allowed tools with the tools callable at this turn.
        """
        tool_schema = self.environment_validator.tool_schema if self.environment_validator else None
        tool_call_fmt = resolve_tool_call_format(scenario, self._tool_call_formats)
        # Check tool_schema for wrapper override (e.g. tool_schema.tool_format.wrapper)
        # This allows the environment validator's tool schema to set the wrapper name
        wrapper_name = resolve_wrapper_name(tool_call_fmt, tool_schema)
        if isinstance(tool_schema, dict):
            ts_wrapper = (tool_schema.get("tool_format") or {}).get("wrapper")
            if ts_wrapper and str(ts_wrapper).strip():
                wrapper_name = str(ts_wrapper).strip()
        allowed_tools = list(callable_tools) if callable_tools is not None else _resolve_allowed_tool_names(
            scenario=scenario,
            tool_schema=tool_schema,
        )
        session_id, workspace_id = _resolve_context_defaults(
            system_context=system_context,
        )
        # Apply wrapper_name override to format config if needed
        fmt = tool_call_fmt
        if wrapper_name != fmt.get("wrapper_name"):
            fmt = dict(fmt)
            fmt["wrapper_name"] = wrapper_name
        context_overrides = {}
        if session_id:
            context_overrides["sessionId"] = session_id
        if workspace_id:
            context_overrides["workspaceId"] = workspace_id
        return {
            "format_config": fmt,
            "allowed_tools": allowed_tools,
            "schema": build_tool_response_schema(
                format_config=fmt,
                allowed_tools=allowed_tools,
                context_overrides=context_overrides,
            ),
        }

    def _generate_assistant_response(
        self,
        *,
        scenario: Dict[str, Any],
        system_context: Dict[str, Any],
        assistant_context: str,
        assistant_prompt: str,
        randomize_params: bool,
        trace_label: Optional[str] = None,
        callable_tools: Optional[List[str]] = None,
        tool_specs: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Generate assistant output, optionally with structured tool schema.

        ``tool_specs`` (tool_list delivery) are the schemas of the tools in the
        request at this turn; they are shown to the generating model only.
        """
        generation_cfg = scenario.get("assistant_generation")
        if not isinstance(generation_cfg, dict):
            generation_cfg = {}

        schema_name = str(generation_cfg.get("schema") or "").strip()
        if not schema_name and str(scenario.get("type") or "").strip().lower() == "tool":
            schema_name = "use_tools_response"
        max_tokens = generation_cfg.get("max_tokens")
        llm_clients = self._get_stage_llm_clients(generation_cfg)
        max_retries = int(generation_cfg.get("max_retries", 3) or 3)
        prompt = f"{assistant_context}\n\n{assistant_prompt}"
        if schema_name == "use_tools_response":
            contract = self._resolve_tool_response_contract(scenario, system_context, callable_tools)
            prompt = build_tool_generation_prompt(
                format_config=contract["format_config"],
                base_prompt=prompt,
                allowed_tools=contract["allowed_tools"],
            )
            if tool_specs:
                prompt = (
                    f"{prompt}\n\nTools in this request (JSON schemas). Call only these, with arguments "
                    "that match their schemas:\n" + "\n".join(json.dumps(spec) for spec in tool_specs)
                )
            payload = self._call_llm_structured(
                prompt=prompt,
                schema=contract["schema"],
                randomize=randomize_params,
                trace_label=trace_label,
                max_tokens=max_tokens,
                llm_clients=llm_clients,
                max_retries=max_retries,
            )
            return json.dumps(payload)

        return self._call_llm(
            prompt,
            randomize_params,
            trace_label=trace_label,
            max_tokens=max_tokens,
            llm_clients=llm_clients,
            max_retries=max_retries,
        )

    def _build_metadata_labels(
        self,
        scenario_key: str,
        scenario: Dict[str, Any],
        environment_mode: str,
        stage_failures: List[str],
        environment_trace: Optional[Dict[str, Any]],
        generated_environment: Dict[str, Any],
        privacy_trace: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build structured labels for downstream filtering and KTO/GRPO slicing."""
        return build_metadata_labels(
            scenario_key=scenario_key,
            scenario=scenario,
            environment_mode=environment_mode,
            stage_failures=stage_failures,
            environment_trace=environment_trace,
            generated_environment=generated_environment,
            privacy_trace=privacy_trace,
            label_mappings=self._label_mappings,
        )

    def _resolve_privacy_profile_name(self, scenario: Dict[str, Any]) -> Optional[str]:
        seed_data = scenario.get("seed_data") if isinstance(scenario, dict) else None
        if isinstance(seed_data, dict):
            profile_name = str(seed_data.get("preprocess_profile") or "").strip()
            if profile_name:
                return profile_name
        if self._privacy_settings.get("enabled"):
            profile_name = str(self._privacy_settings.get("profile") or "").strip()
            if profile_name:
                return profile_name
        return None

    def _get_privacy_preprocessor(self, profile_name: str) -> PrivacyPreprocessor:
        if self.input_snapshot is not None and not self._privacy_profiles["profiles"].get(profile_name):
            raise ValueError("Selected privacy profile is absent from snapshot")
        if profile_name not in self._privacy_preprocessor_cache:
            self._privacy_preprocessor_cache[profile_name] = self._privacy_preprocessor_factory(
                profile_name=profile_name,
                profiles_registry=self._privacy_profiles,
            )
        return self._privacy_preprocessor_cache[profile_name]

    def _resolve_doc_seed(
        self,
        scenario: Dict[str, Any],
        doc_context: Optional[DocFile],
    ) -> Optional[Dict[str, Any]]:
        if doc_context is None:
            return None
        if not bool((self._privacy_settings.get("apply_to") or {}).get("docs", True)):
            return {"content": doc_context.content, "privacy": None}

        profile_name = self._resolve_privacy_profile_name(scenario)
        if not profile_name:
            return {"content": doc_context.content, "privacy": None}

        cache_key = (profile_name, doc_context.path)
        if cache_key not in self._privacy_doc_cache:
            result = self._get_privacy_preprocessor(profile_name).process_text(
                doc_context.content,
                scope_key=doc_context.path,
            )
            self._privacy_doc_cache[cache_key] = {
                "content": result.sanitized_text,
                "privacy": result.to_metadata(),
            }
        return deepcopy(self._privacy_doc_cache[cache_key])

    def _sanitize_generated_output(
        self,
        *,
        scenario_key: str,
        scenario: Dict[str, Any],
        example: Dict[str, Any],
        checks: Sequence[Dict[str, Any]] = (),
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        if not bool((self._privacy_settings.get("apply_to") or {}).get("generated_output", False)):
            return example, None

        profile_name = self._resolve_privacy_profile_name(scenario)
        if not profile_name:
            return example, None

        payload: Dict[str, Any] = {}
        for field_name in ("conversations", "conversation_trace"):
            if field_name in example:
                payload[field_name] = deepcopy(example[field_name])
        # A check's detail may quote the conversation, and is saved in the row with it.
        with_detail = [check for check in checks if isinstance(check.get("detail"), str)]
        if with_detail:
            payload["check_details"] = [check["detail"] for check in with_detail]
        if not payload:
            return example, None

        sanitized_payload, reports = self._get_privacy_preprocessor(profile_name).sanitize_payload(
            payload,
            scope_key=f"{scenario_key}:generated_output",
        )
        for check, detail in zip(with_detail, sanitized_payload.pop("check_details", [])):
            check["detail"] = detail
        for field_name, value in sanitized_payload.items():
            example[field_name] = value
        return example, self._summarize_privacy_reports(profile_name=profile_name, reports=reports)

    @staticmethod
    def _summarize_privacy_reports(
        *,
        profile_name: str,
        reports: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        labels = set()
        span_count = 0
        for report in reports:
            detection = report.get("detection") if isinstance(report, dict) else None
            if not isinstance(detection, dict):
                continue
            for label in detection.get("labels") or []:
                if label:
                    labels.add(str(label))
            try:
                span_count += int(detection.get("span_count", 0) or 0)
            except (TypeError, ValueError):
                continue

        summary: Dict[str, Any] = {
            "profile": profile_name,
            "changed": bool(reports),
            "report_count": len(reports),
            "reports": reports,
            "detection": {
                "labels": sorted(labels),
                "span_count": span_count,
            },
        }
        return summary

    @staticmethod
    def _merge_privacy_traces(*traces: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        active_traces = [trace for trace in traces if isinstance(trace, dict)]
        if not active_traces:
            return None

        labels = set()
        span_count = 0
        changed = False
        profiles: List[str] = []
        for trace in active_traces:
            if bool(trace.get("changed")):
                changed = True
            profile_name = str(trace.get("profile") or "").strip()
            if profile_name:
                profiles.append(profile_name)
            detection = trace.get("detection") if isinstance(trace.get("detection"), dict) else {}
            for label in detection.get("labels") or []:
                if label:
                    labels.add(str(label))
            try:
                span_count += int(detection.get("span_count", 0) or 0)
            except (TypeError, ValueError):
                continue

        deduped_profiles = list(dict.fromkeys(profiles))
        merged: Dict[str, Any] = {
            "changed": changed,
            "detection": {
                "labels": sorted(labels),
                "span_count": span_count,
            },
        }
        if len(deduped_profiles) == 1:
            merged["profile"] = deduped_profiles[0]
        elif deduped_profiles:
            merged["profile"] = "multiple"
            merged["profiles"] = deduped_profiles
        return merged

    def _improve_stage(
        self,
        example: Dict,
        stage: str,
        rubrics: List[str],
        max_iterations: int,
        prompt_context: Optional[Dict[str, Any]] = None,
        environment_config: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict, int, bool]:
        """
        Improve a single stage using the improvement engine.

        Args:
            example: Current example
            stage: Stage name (system_prompt, user, thinking, response)
            rubrics: List of rubric keys to apply
            max_iterations: Max improvement iterations

        Returns:
            Tuple of (improved_example, iterations_used, passed)
        """
        if not self.engine or not rubrics:
            return example, 0, True

        try:
            evaluator = None
            if stage == "response" and callable(getattr(self.environment_validator, "candidate_evaluator", None)):
                evaluator = self.environment_validator.candidate_evaluator(environment_config)
            result = self.engine.run(
                example=example,
                rubric_keys=rubrics,
                max_iterations=max_iterations,
                prompt_context=prompt_context,
                **({} if evaluator is None else {"candidate_evaluator": evaluator}),
            )
            return result.improved_example, result.iterations, result.passed
        except Exception as e:
            if self.input_snapshot is not None:
                raise
            if self.logger:
                self.logger.error(f"Stage improvement failed: {e}")
            return example, 0, False

    def _log_stage(self, scenario_key: str, stage: str, event: str, extra: Optional[str] = None) -> None:
        """Emit lightweight stage progress logs when a logger is available."""
        if not self.logger:
            return
        message = f"[{scenario_key}] {stage} {event}"
        if extra:
            message = f"{message} ({extra})"
        self.logger.info(message)

    def _call_llm(
        self,
        prompt: str,
        randomize: bool = True,
        trace_label: Optional[str] = None,
        max_tokens: Optional[int] = None,
        llm_clients: Optional[Sequence[Any]] = None,
        max_retries: int = 3,
    ) -> str:
        """Call LLM for generation with retry and client-chain fallback."""
        return call_llm(
            prompt=prompt,
            default_client=self.llm_client,
            logger=self.logger,
            randomize=randomize,
            trace_label=trace_label,
            max_tokens=max_tokens,
            llm_clients=llm_clients,
            max_retries=max_retries,
        )

    def _call_llm_structured(
        self,
        *,
        prompt: str,
        schema: Dict[str, Any],
        randomize: bool = True,
        system_prompt: Optional[str] = None,
        trace_label: Optional[str] = None,
        max_tokens: Optional[int] = None,
        llm_clients: Optional[Sequence[Any]] = None,
        max_retries: int = 3,
        enforce_schema: bool = False,
    ) -> Dict[str, Any]:
        """Call structured output if available, retrying transient empty failures."""
        return call_llm_structured(
            prompt=prompt,
            schema=schema,
            default_client=self.llm_client,
            logger=self.logger,
            randomize=randomize,
            system_prompt=system_prompt,
            trace_label=trace_label,
            max_tokens=max_tokens,
            llm_clients=llm_clients,
            max_retries=max_retries,
            enforce_schema=enforce_schema,
        )

    def _build_user_context(self, example: Dict) -> str:
        """Build context for user generation from current example."""
        # Include system message if present
        conversations = example.get("conversations", [])
        if conversations and conversations[0]["role"] == "system":
            return f"Given this workspace context:\n{conversations[0]['content']}"
        return ""

    def _build_assistant_context(self, example: Dict, scenario: Dict) -> str:
        """Build context for assistant generation from current example."""
        conversations = example.get("conversations", [])
        context_parts = []

        # System context (if present)
        for msg in conversations:
            if msg["role"] == "system":
                context_parts.append(f"Workspace context:\n{msg['content']}")
                break

        # User request (find the last user message)
        for msg in reversed(conversations):
            if msg["role"] == "user":
                context_parts.append(f"User request:\n{msg['content']}")
                break

        return "\n\n".join(context_parts)

    def _build_loop_assistant_context(self, messages: List[Mapping[str, Any]]) -> str:
        """Build transcript-aware assistant context for multi-turn rollouts."""
        parts: List[str] = []
        for message in messages:
            role = str(message.get("role", "")).strip() or "unknown"
            content = message.get("content")
            if isinstance(content, dict):
                content_str = json.dumps(content)
            else:
                content_str = str(content or "")
            tool_calls = message.get("tool_calls")
            if tool_calls:
                # Native assistant turns (tool_list delivery).
                content_str = "\n".join(part for part in (content_str, f"TOOL CALLS: {json.dumps(tool_calls)}") if part.strip())
            if not content_str.strip():
                continue
            parts.append(f"{role.upper()}:\n{content_str}")
        return "\n\n".join(parts)

    def _synthchat_loop_response(
        self,
        *,
        scenario: Dict[str, Any],
        system_context: Dict[str, Any],
        messages: Sequence[Mapping[str, Any]],
        assistant_prompt: str,
        randomize_params: bool,
        scenario_key: str,
        turn_index: int,
        thinking_content: Optional[str],
    ):
        """Generate one assistant turn for a shared agentic episode."""
        return synthchat_loop_response(
            scenario=scenario,
            system_context=system_context,
            messages=messages,
            assistant_prompt=assistant_prompt,
            randomize_params=randomize_params,
            scenario_key=scenario_key,
            turn_index=turn_index,
            thinking_content=thinking_content,
            build_loop_assistant_context=self._build_loop_assistant_context,
            generate_assistant_response=self._generate_assistant_response,
            parse_response=self._parse_assistant_response,
        )

    def _stringify_assistant_message(self, response: Any) -> str:
        return stringify_assistant_message(response)

    def _validate_agentic_synthchat_response(self, message: Any):
        """Relax eval-only generator-format checks for synthetic loop rollouts."""
        return validate_agentic_synthchat_response(message)

    def _parse_assistant_response(self, content: str, scenario: Dict) -> Dict:
        """Parse assistant response for tool calls and thinking."""
        return parse_assistant_response(
            content,
            scenario,
            wrapper_specs=self._wrapper_specs,
            # An environment runs what it is given, so nothing may be repaired.
            will_run=self.environment_validator is not None,
        )

    def _parse_json_object(self, content: str) -> Optional[Dict[str, Any]]:
        """Parse a JSON object from model output, tolerating code fences."""
        return parse_json_object(content)

    def _normalize_generated_environment(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Accept a few config-driven shapes for generated environment payloads."""
        return normalize_generated_environment(payload)

    def _normalize_generated_assertion(self, assertion: Any) -> Any:
        """Normalize field name aliases in a single assertion dict."""
        return _normalize_generated_assertion(assertion)

    def _render_mocked_workspace_system_prompt(
        self,
        system_context: Dict[str, Any],
        environment_config: Dict[str, Any],
        tool_schema: Optional[Dict[str, Any]],
        format_config: Dict[str, Any],
        tool_call_format: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Render production-style mocked workspace prompt from structured config."""
        return render_workspace_prompt(
            system_context, environment_config, tool_schema,
            format_config=format_config, tool_call_format=tool_call_format,
        )
