"""High-level environment validator for tool-call responses."""

from __future__ import annotations

import re
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .base import EnvironmentRuntime
from .e2b_runtime import E2BEnvironmentRuntime
from .fixture_parser import merge_environment_fixture, parse_environment_fixture
from .local_runtime import LocalEnvironmentRuntime
from .external_executor import ExternalToolExecutor, ExternalToolExecutorError, reject_executor_keys
from .final_text import FINAL_TEXT_ASSERTION_TYPES, VALUE_KINDS, contains_any, parse_reply_flags, reply_flags, ungrounded_values
from .history import EnvironmentHistoryError
from .tool_executor import execute_response_tool_calls
from .tool_loading import ToolLoadingSession
from .types import (
    EnvironmentEpisodeTrace,
    EnvironmentIssue,
    EnvironmentStepResult,
    EnvironmentValidationResult,
    ExecutedToolCall,
)

try:
    import yaml
except ImportError:
    yaml = None


DEFAULT_TOOL_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "Evaluator" / "config" / "tool_schema.yaml"
DEFAULT_EXECUTION_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "Evaluator" / "config" / "environment_execution.yaml"
)


class EnvironmentValidator:
    """Execute tool calls in an isolated runtime and validate state assertions."""

    def __init__(
        self,
        backend: str = "local",
        e2b_template: Optional[str] = None,
        e2b_api_key: Optional[str] = None,
        timeout_seconds: float = 120.0,
        tool_schema_path: Optional[str] = None,
        execution_config_path: Optional[str] = None,
        external_executor: Optional[ExternalToolExecutor] = None,
    ):
        """``external_executor`` is the operator's opt-in command for scenario
        tool calls (see external_executor.py). It is only ever passed here by
        the person running the job, never read from environment configs."""
        backend_normalized = (backend or "local").strip().lower()
        if backend_normalized not in {"local", "e2b"}:
            raise ValueError(f"Unsupported environment backend: {backend}")

        self.backend = backend_normalized
        self.e2b_template = e2b_template
        self.e2b_api_key = e2b_api_key
        self.timeout_seconds = timeout_seconds
        self.tool_schema_path = Path(tool_schema_path) if tool_schema_path else DEFAULT_TOOL_SCHEMA_PATH
        self.execution_config_path = (
            Path(execution_config_path) if execution_config_path else DEFAULT_EXECUTION_CONFIG_PATH
        )

        self.external_executor = external_executor
        self.tool_schema = _load_yaml_file(self.tool_schema_path)
        self.execution_config = _load_execution_config(self.execution_config_path)

    def validate_response(
        self,
        system_prompt: str,
        response: Any,
        environment_config: Optional[Dict[str, Any]] = None,
        expected_tools: Optional[Iterable[str]] = None,
    ) -> EnvironmentValidationResult:
        """Validate a response by executing its tool calls against runtime state."""
        session = self.start_session(system_prompt=system_prompt, environment_config=environment_config)
        try:
            session.execute_response(response)
            return session.finalize(expected_tools=expected_tools, total_turns=1, stop_reason="single_response")
        finally:
            session.close()

    def start_session(
        self,
        system_prompt: str,
        environment_config: Optional[Dict[str, Any]] = None,
    ) -> "EnvironmentSession":
        """Create a persistent environment session for multi-turn episodes."""
        return EnvironmentSession(
            validator=self,
            system_prompt=system_prompt,
            environment_config=environment_config or {},
        )

    def _create_runtime(self) -> EnvironmentRuntime:
        if self.backend == "local":
            return LocalEnvironmentRuntime()
        return E2BEnvironmentRuntime(
            template=self.e2b_template,
            api_key=self.e2b_api_key,
            timeout_seconds=self.timeout_seconds,
        )


@dataclass
class EnvironmentSession:
    """Persistent runtime session for one environment-backed episode."""

    validator: EnvironmentValidator
    system_prompt: str
    environment_config: Dict[str, Any] = field(default_factory=dict)
    runtime: EnvironmentRuntime = field(init=False)
    assertions: List[Dict[str, Any]] = field(init=False, default_factory=list)
    allowed_tools: Optional[Iterable[str]] = field(init=False, default=None)
    max_steps: int = field(init=False, default=0)
    action_hints: Dict[str, str] = field(init=False, default_factory=dict)
    key_hints: Dict[str, List[str]] = field(init=False, default_factory=dict)
    verb_rules: Dict[str, List[str]] = field(init=False, default_factory=dict)
    read_output: Dict[str, Any] = field(init=False, default_factory=dict)
    strict_schema: bool = field(init=False, default=False)
    default_action: str = field(init=False, default="simulate")
    loop_mode: str = field(init=False, default="strict")
    continue_on_execution_error: bool = field(init=False, default=False)
    tool_loading: Optional[ToolLoadingSession] = field(init=False, default=None)
    # The id sent to an external tool executor; ``None`` unless the operator asked for ids.
    episode_id: Optional[str] = field(init=False, default=None)
    issues: List[EnvironmentIssue] = field(init=False, default_factory=list)
    executed_tools: List[ExecutedToolCall] = field(init=False, default_factory=list)
    steps: List[EnvironmentStepResult] = field(init=False, default_factory=list)
    # Scripted earlier turns replayed before the first live turn (mid-conversation
    # starts). They change runtime and loaded-tool state but are kept out of
    # ``steps``, ``executed_tools`` and ``issues``, so nothing live counts them.
    history_steps: List[EnvironmentStepResult] = field(init=False, default_factory=list)
    closed: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        config = self.environment_config or {}
        self.assertions = config.get("assertions", []) if isinstance(config.get("assertions"), list) else []
        # ``must_try``: lookups the model must make before it may stop. Each
        # one is a ``tool_called`` check, so giving up early fails.
        must_try = config.get("must_try") or []
        if not isinstance(must_try, list):
            raise ValueError("environment.must_try must be a list of {tool, arguments} lookups")
        for item in must_try:
            if not isinstance(item, dict) or not isinstance(item.get("tool"), str):
                raise ValueError("environment.must_try entries need a 'tool' name (and optional 'arguments')")
            self.assertions = [
                *self.assertions,
                {"type": "tool_called", "tool": item["tool"], "arguments": dict(item.get("arguments") or {}),
                 "id": item.get("id") or f"must_try:{item['tool']}"},
            ]
        self.allowed_tools = config.get("allowed_tools")
        self.max_steps = int(config.get("max_steps", 0) or 0)
        execution_overrides = config.get("execution") if isinstance(config.get("execution"), dict) else {}
        self.strict_schema = bool(
            execution_overrides.get(
                "strict_schema",
                self.validator.execution_config.get("strict_schema", False),
            )
        )
        self.default_action = str(
            execution_overrides.get(
                "default_action",
                self.validator.execution_config.get("default_action", "simulate"),
            )
        ).strip().lower() or "simulate"

        global_action_hints = self.validator.execution_config.get("tool_action_hints", {})
        override_action_hints = (
            execution_overrides.get("tool_action_hints")
            if isinstance(execution_overrides.get("tool_action_hints"), dict)
            else {}
        )
        inline_action_hints = config.get("action_hints") if isinstance(config.get("action_hints"), dict) else {}
        self.action_hints = _merge_dicts(
            _merge_dicts(global_action_hints, override_action_hints),
            inline_action_hints,
        )
        # Scenario and generated environments may never configure command execution.
        reject_executor_keys(config)
        # Raises ToolLoadingConfigError (naming the bad key) on a malformed block.
        self.tool_loading = ToolLoadingSession.from_environment_config(config)
        if self.tool_loading is not None:
            self.action_hints = _merge_dicts(self.action_hints, self.tool_loading.config.action_hints())
            executor = getattr(self.validator, "external_executor", None)
            if isinstance(executor, ExternalToolExecutor):
                executor = executor.for_episode()
                self.episode_id = executor.episode_id
            self.tool_loading.executor = executor

        override_key_hints = execution_overrides.get("key_hints")
        if not isinstance(override_key_hints, dict):
            override_key_hints = {}
        self.key_hints = _merge_rule_lists(
            self.validator.execution_config.get("key_hints", {}),
            override_key_hints,
        )

        override_verb_rules = execution_overrides.get("verb_rules")
        if not isinstance(override_verb_rules, dict):
            override_verb_rules = {}
        self.verb_rules = _merge_rule_lists(
            self.validator.execution_config.get("verb_rules", {}),
            override_verb_rules,
        )

        override_read_output = execution_overrides.get("read_output")
        if not isinstance(override_read_output, dict):
            override_read_output = {}
        self.read_output = _merge_dicts(
            self.validator.execution_config.get("read_output", {}),
            override_read_output,
        )

        self.runtime = self.validator._create_runtime()
        loop_cfg = config.get("loop") if isinstance(config.get("loop"), dict) else {}
        self.loop_mode = str(loop_cfg.get("mode", "strict") or "strict").strip().lower()
        self.continue_on_execution_error = bool(
            loop_cfg.get(
                "continue_on_execution_error",
                self.loop_mode == "agentic",
            )
        )

        fixture = merge_environment_fixture(
            parse_environment_fixture(self.system_prompt),
            config.get("fixture"),
        )
        self.runtime.setup(fixture)

    @property
    def argument_schemas(self) -> Dict[str, Dict[str, Any]]:
        """Tool name to argument schema, as far as the environment's config declares them."""
        return {} if self.tool_loading is None else self.tool_loading.config.argument_schemas()

    def execute_response(self, response: Any, *, cut_off: bool = False) -> EnvironmentStepResult:
        """Execute one assistant response against the persistent runtime.

        ``cut_off``: the model was stopped before it ended the response.
        """
        step = self._run_step(response, turn_index=len(self.steps) + 1, history=False, cut_off=cut_off)
        self.issues.extend(step.issues)
        self.executed_tools.extend(step.executed_tools)
        self.steps.append(step)
        return step

    def execute_history_response(self, response: Any) -> EnvironmentStepResult:
        """Replay one scripted earlier assistant turn before the first live turn.

        The turn must run cleanly: any issue (a call before its group is
        loaded, wrong arguments, a group loaded twice, ...) raises
        :class:`EnvironmentHistoryError`, because a broken history would show
        the model a conversation the environment never produced.
        """
        if self.steps:
            raise RuntimeError("earlier turns must be replayed before the first live turn")
        step = self._run_step(response, turn_index=0, history=True)
        if step.issues:
            problems = "; ".join(issue.message for issue in step.issues)
            raise EnvironmentHistoryError(
                f"environment.history step {len(self.history_steps) + 1} did not replay cleanly: {problems}"
            )
        self.history_steps.append(step)
        return step

    def _run_step(
        self, response: Any, *, turn_index: int, history: bool, cut_off: bool = False
    ) -> EnvironmentStepResult:
        if self.closed:
            raise RuntimeError("Environment session is closed")

        step_issues: List[EnvironmentIssue] = []
        before_signature = self._state_signature()
        if self.tool_loading is not None:
            self.tool_loading.begin_turn(turn_index, history=history)
        try:
            executions, exec_issues = execute_response_tool_calls(
                runtime=self.runtime,
                response=response,
                allowed_tools=self.allowed_tools,
                tool_schema=self.validator.tool_schema,
                action_hints=self.action_hints,
                strict_schema=self.strict_schema,
                key_hints=self.key_hints,
                verb_rules=self.verb_rules,
                default_action=self.default_action,
                read_output=self.read_output,
                wrapper_specs=getattr(self.validator, "wrapper_specs", None),
                catalog=getattr(self.validator, "catalog", None),
                allowed_actions=getattr(self.validator, "allowed_actions", None),
                simulate_only=getattr(self.validator, "simulate_only", False),
                safe_errors=getattr(self.validator, "safe_errors", False),
                max_tool_calls=(None if not getattr(self.validator, "bounded_execution", False)
                    else max(0, self.max_steps - len(self.executed_tools))),
                call_gate=None if self.tool_loading is None else self.tool_loading.gate,
                argument_schemas=self.argument_schemas,
                cut_off=cut_off,
            )
        except ExternalToolExecutorError:
            # The operator's command failed: stop loudly, never score it as the model's mistake.
            raise
        except Exception as exc:
            if getattr(self.validator, "safe_errors", False):
                raise
            executions = []
            exec_issues = [EnvironmentIssue("error", f"Environment validation failed: {exc}")]
        tool_loading_events = None
        context_messages: List[Dict[str, str]] = []
        if self.tool_loading is not None:
            self.tool_loading.answer_runtime_errors(executions)
            tool_loading_events, context_messages = self.tool_loading.end_turn()

        step_issues.extend(exec_issues)
        after_signature = self._state_signature()
        state_changed = before_signature != after_signature
        has_errors = any(issue.level.lower() == "error" for issue in step_issues)
        recoverable_error = has_errors and all(issue.recoverable is not False for issue in step_issues)
        hard_error = has_errors and not (self.continue_on_execution_error and recoverable_error)

        step = EnvironmentStepResult(
            turn_index=turn_index,
            executed_tools=executions,
            issues=step_issues,
            hard_error=hard_error,
            recoverable_error=recoverable_error,
            state_changed=state_changed,
            action_signature=_build_action_signature(executions),
            issue_signature=_build_issue_signature(step_issues),
            tool_loading_events=tool_loading_events,
            context_messages=context_messages,
        )
        return step

    def _state_signature(self) -> str:
        """Runtime state plus loaded tool groups, so a load counts as progress."""
        signature = _snapshot_signature(self.runtime)
        if self.tool_loading is None:
            return signature
        return f"{signature}|tool_loading:{self.tool_loading.signature()}"

    def finalize(
        self,
        expected_tools: Optional[Iterable[str]] = None,
        total_turns: Optional[int] = None,
        stop_reason: Optional[str] = None,
        final_text: Optional[str] = None,
        transcript: Optional[Sequence[str]] = None,
        final: bool = False,
    ) -> EnvironmentValidationResult:
        """Run final checks and return the aggregate environment result.

        ``final_text`` is the model's final reply and ``transcript`` every
        message text the episode showed before it (system, user, tool
        results, history). ``final_text_*`` assertions need both. On a
        preview during the loop (``final`` false) without a reply they are
        skipped and the result is marked ``final_text_pending``; at the end
        of the episode (``final`` true) a missing reply fails them.
        """
        self._final_text = final_text
        self._transcript = list(transcript or [])
        self._final = final
        assertions_run = 0
        snapshot: Dict[str, Any] = {}
        final_issues = [_normalize_final_issue(issue) for issue in self.issues]

        if self.max_steps and len(self.executed_tools) > self.max_steps:
            final_issues.append(
                EnvironmentIssue(
                    "error",
                    f"Response executed {len(self.executed_tools)} tool calls, exceeding max_steps={self.max_steps}",
                )
            )

        if expected_tools:
            expected = set(expected_tools)
            called = {tool.name for tool in self.executed_tools}
            missing = sorted(expected - called)
            if missing:
                final_issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Expected tool(s) not executed in environment simulation: {', '.join(missing)}",
                    )
                )

        if isinstance(self.assertions, list):
            runtime_assertions = [item for item in self.assertions if not _is_session_assertion(item)]
            session_assertions = [item for item in self.assertions if _is_session_assertion(item)]
            assertion_issues = _run_assertions(self.runtime, runtime_assertions)
            assertion_issues.extend(_run_session_assertions(self, session_assertions))
            assertions_run = len(self.assertions)
            final_issues.extend(assertion_issues)

        try:
            snapshot = self.runtime.snapshot()
        except Exception as exc:
            final_issues.append(EnvironmentIssue("warning", f"Environment snapshot warning: {exc}"))

        hard_failure = any(step.hard_error for step in self.steps)
        passed = all(issue.level.lower() != "error" for issue in final_issues) and not hard_failure
        trace = EnvironmentEpisodeTrace(
            steps=list(self.steps),
            total_turns=total_turns if total_turns is not None else len(self.steps),
            total_tool_calls=len(self.executed_tools),
            stop_reason=stop_reason,
            hard_failure=hard_failure,
            recovered_after_error=_did_recover_after_error(self.steps, passed),
        )
        pending = (
            not final
            and final_text is None
            and any(isinstance(item, dict) and item.get("type") in FINAL_TEXT_ASSERTION_TYPES for item in self.assertions)
        )
        return EnvironmentValidationResult(
            final_text_pending=pending,
            passed=passed,
            issues=final_issues,
            executed_tools=list(self.executed_tools),
            assertions_run=assertions_run,
            snapshot=snapshot,
            episode_trace=trace,
            tool_loading=(
                None if self.tool_loading is None else self.tool_loading.summary(self.executed_tools)
            ),
            episode_id=self.episode_id,
        )

    def run_check(self, assertion: Mapping[str, Any]) -> Tuple[str, Optional[str]]:
        """One assertion on the finished episode, apart from the environment's own.

        Returns ``pass``, ``fail`` or ``error`` with the assertion's message. An
        ``error`` means that it could not be tested, for example because it is
        malformed: that says nothing about the answer. Call it after
        :meth:`finalize`, which knows the final reply.
        """
        item = dict(assertion)
        try:
            issues = (
                _run_session_assertions(self, [item])
                if _is_session_assertion(item)
                else _run_assertions(self.runtime, [item])
            )
            for issue in issues:
                if issue.code == "final_text_unmatched_quote":
                    continue  # only a note for a person
                # Every real failure starts like this. The rest are setup problems.
                failed = issue.level.lower() == "error" and issue.message.startswith("Assertion failed")
                if issue.message.startswith("Assertion failed reading"):
                    # A missing file is the answer's doing, an unreadable one may not be.
                    failed = not self.runtime.exists(str(item.get("path", "")).strip())
                return ("fail" if failed else "error"), issue.message
        except Exception as exc:
            return "error", f"{type(exc).__name__}: {exc}"
        return "pass", None

    def close(self) -> None:
        """Tear down the underlying runtime."""
        if self.closed:
            return
        self.closed = True
        try:
            self.runtime.teardown()
        except Exception as exc:
            self.issues.append(EnvironmentIssue("warning", f"Environment teardown warning: {exc}"))


def _run_assertions(runtime: EnvironmentRuntime, assertions: List[Dict[str, Any]]) -> List[EnvironmentIssue]:
    issues: List[EnvironmentIssue] = []
    for assertion in assertions:
        if not isinstance(assertion, dict):
            issues.append(EnvironmentIssue("warning", "Skipping malformed assertion (expected object)"))
            continue

        atype = str(assertion.get("type", "")).strip()
        path = str(assertion.get("path", "")).strip()

        if atype == "path_exists":
            if not runtime.exists(path):
                issues.append(EnvironmentIssue("error", f"Assertion failed: expected path to exist: {path}"))
            continue

        if atype == "path_not_exists":
            if runtime.exists(path):
                issues.append(EnvironmentIssue("error", f"Assertion failed: expected path to be absent: {path}"))
            continue

        if atype == "file_contains":
            needle = str(assertion.get("text", ""))
            content, error = _read_file(runtime, path)
            if error:
                issues.append(EnvironmentIssue("error", error, code="assertion_read_failed", recoverable=False))
                continue
            if needle not in content:
                issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Assertion failed: '{path}' does not contain expected text",
                        code="assertion_file_contains",
                        recoverable=False,
                    )
                )
            continue

        if atype == "file_contains_any":
            needles = assertion.get("texts")
            if not isinstance(needles, list) or not needles:
                issues.append(EnvironmentIssue("warning", "Assertion file_contains_any missing 'texts'"))
                continue
            content, error = _read_file(runtime, path)
            if error:
                issues.append(EnvironmentIssue("error", error, code="assertion_read_failed", recoverable=False))
                continue
            if not any(str(needle) in content for needle in needles):
                issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Assertion failed: '{path}' does not contain any expected text",
                        code="assertion_file_contains_any",
                        recoverable=False,
                    )
                )
            continue

        if atype == "file_contains_all":
            needles = assertion.get("texts")
            if not isinstance(needles, list) or not needles:
                issues.append(EnvironmentIssue("warning", "Assertion file_contains_all missing 'texts'"))
                continue
            content, error = _read_file(runtime, path)
            if error:
                issues.append(EnvironmentIssue("error", error, code="assertion_read_failed", recoverable=False))
                continue
            missing = [str(needle) for needle in needles if str(needle) not in content]
            if missing:
                issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Assertion failed: '{path}' is missing required text fragments",
                        code="assertion_file_contains_all",
                        recoverable=False,
                    )
                )
            continue

        if atype == "file_not_contains":
            needle = str(assertion.get("text", ""))
            content, error = _read_file(runtime, path)
            if error:
                issues.append(EnvironmentIssue("error", error, code="assertion_read_failed", recoverable=False))
                continue
            if needle in content:
                issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Assertion failed: '{path}' contains forbidden text",
                        code="assertion_file_not_contains",
                        recoverable=False,
                    )
                )
            continue

        if atype == "file_not_contains_any":
            needles = assertion.get("texts")
            if not isinstance(needles, list) or not needles:
                issues.append(EnvironmentIssue("warning", "Assertion file_not_contains_any missing 'texts'"))
                continue
            content, error = _read_file(runtime, path)
            if error:
                issues.append(EnvironmentIssue("error", error, code="assertion_read_failed", recoverable=False))
                continue
            if any(str(needle) in content for needle in needles):
                issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Assertion failed: '{path}' contains forbidden text fragment",
                        code="assertion_file_not_contains_any",
                        recoverable=False,
                    )
                )
            continue

        if atype == "file_matches_regex":
            pattern = str(assertion.get("pattern", ""))
            if not pattern:
                issues.append(EnvironmentIssue("warning", "Assertion file_matches_regex missing 'pattern'"))
                continue
            content, error = _read_file(runtime, path)
            if error:
                issues.append(EnvironmentIssue("error", error, code="assertion_read_failed", recoverable=False))
                continue
            if re.search(pattern, content, re.MULTILINE) is None:
                issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Assertion failed: '{path}' does not match expected regex",
                        code="assertion_file_matches_regex",
                        recoverable=False,
                    )
                )
            continue

        if atype in {"file_line_contains", "file_line_not_contains"}:
            expected_text = str(assertion.get("text", ""))
            line_number = int(assertion.get("line", 0) or 0)
            if line_number <= 0:
                issues.append(EnvironmentIssue("warning", f"Assertion {atype} missing valid 'line'"))
                continue
            content, error = _read_file(runtime, path)
            if error:
                issues.append(EnvironmentIssue("error", error, code="assertion_read_failed", recoverable=False))
                continue
            lines = content.splitlines()
            if line_number > len(lines):
                issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Assertion failed: '{path}' has no line {line_number}",
                        code="assertion_line_missing",
                        recoverable=False,
                    )
                )
                continue
            line = lines[line_number - 1]
            contains = expected_text in line
            if atype == "file_line_contains" and not contains:
                issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Assertion failed: line {line_number} of '{path}' does not contain expected text",
                        code="assertion_file_line_contains",
                        recoverable=False,
                    )
                )
            if atype == "file_line_not_contains" and contains:
                issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Assertion failed: line {line_number} of '{path}' contains forbidden text",
                        code="assertion_file_line_not_contains",
                        recoverable=False,
                    )
                )
            continue

        if atype == "dir_contains":
            item_name = str(assertion.get("item", "")).strip()
            if not item_name:
                issues.append(EnvironmentIssue("warning", "Assertion dir_contains missing 'item'"))
                continue
            items = runtime.list_dir(path or ".")
            if item_name not in items:
                issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Assertion failed: directory '{path or '.'}' does not contain '{item_name}'",
                    )
                )
            continue

        if atype == "frontmatter_has_key":
            field = str(assertion.get("field", "")).strip()
            if not field:
                issues.append(EnvironmentIssue("warning", "Assertion frontmatter_has_key missing 'field'"))
                continue
            frontmatter, error = _read_frontmatter(runtime, path)
            if error:
                issues.append(EnvironmentIssue("error", error))
                continue
            if field not in frontmatter:
                issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Assertion failed: '{path}' front matter is missing key '{field}'",
                    )
                )
            continue

        if atype == "frontmatter_has_keys":
            fields = assertion.get("fields")
            if not isinstance(fields, list):
                issues.append(EnvironmentIssue("warning", "Assertion frontmatter_has_keys missing 'fields' list"))
                continue
            required_fields = [str(field).strip() for field in fields if str(field).strip()]
            if not required_fields:
                issues.append(EnvironmentIssue("warning", "Assertion frontmatter_has_keys has no non-empty fields"))
                continue
            frontmatter, error = _read_frontmatter(runtime, path)
            if error:
                issues.append(EnvironmentIssue("error", error))
                continue
            missing = [field for field in required_fields if field not in frontmatter]
            if missing:
                issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Assertion failed: '{path}' front matter is missing required keys: {', '.join(missing)}",
                    )
                )
            continue

        if atype == "frontmatter_field_equals":
            field = str(assertion.get("field", "")).strip()
            expected = assertion.get("value")
            if not field:
                issues.append(EnvironmentIssue("warning", "Assertion frontmatter_field_equals missing 'field'"))
                continue
            frontmatter, error = _read_frontmatter(runtime, path)
            if error:
                issues.append(EnvironmentIssue("error", error))
                continue
            actual = frontmatter.get(field)
            if actual != expected:
                issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Assertion failed: '{path}' front matter field '{field}' expected {expected!r}, got {actual!r}",
                    )
                )
            continue

        if atype == "frontmatter_field_contains":
            field = str(assertion.get("field", "")).strip()
            expected = assertion.get("value")
            if not field:
                issues.append(EnvironmentIssue("warning", "Assertion frontmatter_field_contains missing 'field'"))
                continue
            frontmatter, error = _read_frontmatter(runtime, path)
            if error:
                issues.append(EnvironmentIssue("error", error))
                continue
            actual = frontmatter.get(field)
            if not _value_contains(actual, expected):
                issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Assertion failed: '{path}' front matter field '{field}' does not contain {expected!r}",
                    )
                )
            continue

        issues.append(EnvironmentIssue("warning", f"Unknown assertion type: {atype}"))

    return issues


SESSION_ASSERTION_TYPES = (
    frozenset({"tool_called", "tool_not_called", "group_loaded", "tool_arguments_match"}) | FINAL_TEXT_ASSERTION_TYPES
)


# What each assertion needs, and what it may have besides.
_ASSERTION_KEYS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "path_exists": (("path",), ()),
    "path_not_exists": (("path",), ()),
    "file_contains": (("path", "text"), ()),
    "file_contains_any": (("path", "texts"), ()),
    "file_contains_all": (("path", "texts"), ()),
    "file_not_contains": (("path", "text"), ()),
    "file_not_contains_any": (("path", "texts"), ()),
    "file_matches_regex": (("path", "pattern"), ()),
    "file_line_contains": (("path", "line", "text"), ()),
    "file_line_not_contains": (("path", "line", "text"), ()),
    "dir_contains": (("item",), ("path",)),
    "frontmatter_has_key": (("path", "field"), ()),
    "frontmatter_has_keys": (("path", "fields"), ()),
    "frontmatter_field_equals": (("path", "field", "value"), ()),
    "frontmatter_field_contains": (("path", "field", "value"), ()),
    "tool_called": (("tool",), ("status", "arguments")),
    "tool_not_called": (("tool",), ()),
    "tool_arguments_match": (("tool",), ("items", "fields", "equal_except")),
    "group_loaded": (("group",), ()),
    "final_text_contains_any": (("texts",), ()),
    "final_text_not_contains_any": (("texts",), ()),
    "final_text_grounded": ((), ("kinds", "allowed", "arithmetic")),
}
_VARIABLE = re.compile(r"\{\w+\}")


def assertion_problem(assertion: Any, *, variables_allowed: bool = False) -> Optional[str]:
    """Why an assertion can't settle whether an answer is right (``None`` when it can).

    Stricter than running it: a forgotten or misspelled key would let every
    answer pass, or none. With ``variables_allowed`` a value that is only a
    template variable, such as ``{task_total}``, is left for later.
    """
    if not isinstance(assertion, Mapping):
        return "the assertion must be a mapping, such as {type: path_exists, path: notes.md}"
    atype = assertion.get("type")
    if atype == "final_text_flags":
        return "final_text_flags only marks things for a person and never fails, so it can't check an answer"
    if not isinstance(atype, str) or atype not in _ASSERTION_KEYS:
        return f"unknown assertion type: {atype}"
    needed, optional = _ASSERTION_KEYS[atype]
    missing = [key for key in needed if key not in assertion]
    unknown = sorted(str(key) for key in set(assertion) - {"type", *needed, *optional})
    if missing or unknown:
        return f"{atype} " + " and ".join(
            part for part in (missing and f"needs {', '.join(missing)}", unknown and f"doesn't read {', '.join(unknown)}") if part
        )
    for key in needed:
        value = assertion[key]
        if key == "value" or (variables_allowed and isinstance(value, str) and _VARIABLE.fullmatch(value.strip())):
            continue
        if key in {"texts", "fields"}:
            if not isinstance(value, list) or not value or any(item is None or not str(item).strip() for item in value):
                return f"{atype}: {key} must be a list of non-empty texts"
        elif key == "line":
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                return f"{atype}: line must be a whole number, 1 or more"
        elif value is None or isinstance(value, (Mapping, list)) or not str(value).strip():
            return f"{atype}: {key} must be a non-empty text"
        if key == "pattern":
            try:
                re.compile(str(value))
            except re.error as exc:
                return f"{atype}: bad pattern: {exc}"
    if "arguments" in assertion and not isinstance(assertion["arguments"], Mapping):
        return f"{atype}: arguments must be a mapping"
    return None


def _is_session_assertion(assertion: Any) -> bool:
    return isinstance(assertion, dict) and str(assertion.get("type", "")).strip() in SESSION_ASSERTION_TYPES


def _run_session_assertions(session: "EnvironmentSession", assertions: List[Dict[str, Any]]) -> List[EnvironmentIssue]:
    """Assertions on the episode's calls rather than on runtime files.

    ``tool_called``: some executed call to ``tool`` has ``status`` (default
    ``ok``) and, when given, arguments containing every ``arguments`` key with
    an equal value. ``group_loaded``: the tool group ``group`` was loaded.
    """
    issues: List[EnvironmentIssue] = []
    for assertion in assertions:
        atype = str(assertion.get("type", "")).strip()
        if atype in FINAL_TEXT_ASSERTION_TYPES:
            issues.extend(_final_text_assertion(session, assertion, atype))
            continue
        if atype == "tool_not_called":
            tool = str(assertion.get("tool", "")).strip()
            if any(call.name == tool for call in session.executed_tools):
                issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Assertion failed: '{tool}' was called but must not be",
                        code="assertion_tool_not_called",
                        recoverable=False,
                    )
                )
            continue
        if atype == "tool_called":
            tool = str(assertion.get("tool", "")).strip()
            if not tool:
                issues.append(EnvironmentIssue("warning", "Assertion tool_called missing 'tool'"))
                continue
            status = str(assertion.get("status", "ok")).strip()
            expected_args = assertion.get("arguments") if isinstance(assertion.get("arguments"), dict) else {}
            matched = any(
                call.name == tool
                and call.status == status
                and all(call.arguments.get(key) == value for key, value in expected_args.items())
                for call in session.executed_tools
            )
            if not matched:
                issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Assertion failed: no '{status}' call to '{tool}' with the expected arguments",
                        code="assertion_tool_called",
                        recoverable=False,
                    )
                )
            continue
        if atype == "tool_arguments_match":
            issues.extend(_tool_arguments_match(session, assertion))
            continue
        if atype == "group_loaded":
            group = str(assertion.get("group", "")).strip()
            if session.tool_loading is None:
                issues.append(
                    EnvironmentIssue(
                        "error",
                        "Assertion group_loaded requires a tool_loading block in the environment config",
                        code="assertion_group_loaded",
                        recoverable=False,
                    )
                )
                continue
            if group not in session.tool_loading.loaded:
                issues.append(
                    EnvironmentIssue(
                        "error",
                        f"Assertion failed: tool group '{group}' was not loaded",
                        code="assertion_group_loaded",
                        recoverable=False,
                    )
                )
    return issues


_ARGUMENTS_MATCH_KEYS = {"type", "id", "tool", "items", "fields", "equal_except"}


def _tool_arguments_match(session: "EnvironmentSession", assertion: Dict[str, Any]) -> List[EnvironmentIssue]:
    """``tool_arguments_match``: every call to ``tool`` keeps its arguments within bounds.

    ``items`` (optional) is a JSON pointer to a list in the arguments; each
    entry is checked, else the arguments object itself. ``fields`` maps a
    field to a regular expression its string value must match in full.
    ``equal_except`` (``{fields: [a, b], ignore: <regex>}``) requires those
    fields to be identical once text matching ``ignore`` is removed (an edit
    that changes only a time). A tool never called passes; pair it with
    ``tool_called``.
    """
    code = "assertion_tool_arguments_match"

    def malformed(problem: str) -> List[EnvironmentIssue]:
        return [EnvironmentIssue("error", f"Assertion tool_arguments_match is malformed: {problem}", code=code, recoverable=False)]

    unknown = sorted(set(assertion) - _ARGUMENTS_MATCH_KEYS)
    if unknown:
        return malformed(f"unknown keys: {', '.join(unknown)}")
    tool = str(assertion.get("tool", "")).strip()
    fields = assertion.get("fields") or {}
    equal = assertion.get("equal_except")
    if not tool or not isinstance(fields, dict) or (not fields and not equal):
        return malformed("needs a tool and fields and/or equal_except")
    try:
        patterns = {name: re.compile(str(pattern)) for name, pattern in fields.items()}
        if equal is not None:
            if not isinstance(equal, dict) or not isinstance(equal.get("fields"), list) or len(equal["fields"]) < 2:
                return malformed("equal_except needs fields (two or more) and ignore")
            ignore = re.compile(str(equal.get("ignore", "")))
    except re.error as exc:
        return malformed(f"bad regex: {exc}")
    pointer = assertion.get("items")
    problems: List[str] = []
    calls = [call for call in session.executed_tools if call.name == tool]
    for number, call in enumerate(calls, start=1):
        entries: Any = call.arguments
        if pointer:
            for part in str(pointer).strip("/").split("/"):
                key = part.replace("~1", "/").replace("~0", "~")
                if isinstance(entries, dict):
                    entries = entries.get(key)
                elif isinstance(entries, list) and key.isdigit() and int(key) < len(entries):
                    entries = entries[int(key)]
                else:
                    entries = None
            if not isinstance(entries, list):
                problems.append(f"call {number}: {pointer} is not a list")
                continue
        else:
            entries = [entries]
        for index, entry in enumerate(entries):
            where = f"call {number}" + (f" {pointer}/{index}" if pointer else "")
            if not isinstance(entry, dict):
                problems.append(f"{where}: not an object")
                continue
            for name, pattern in patterns.items():
                value = entry.get(name)
                if not isinstance(value, str) or pattern.fullmatch(value) is None:
                    problems.append(f"{where}: {name} {json.dumps(value, ensure_ascii=False)[:120]} does not match")
            if equal is not None:
                names = [str(name) for name in equal["fields"]]
                values = [entry.get(name) for name in names]
                if not all(isinstance(value, str) for value in values) or len({ignore.sub("", value) for value in values}) != 1:
                    problems.append(f"{where}: {', '.join(names)} differ beyond what may change")
    if problems:
        return [EnvironmentIssue("error", f"Assertion failed: '{tool}' arguments out of bounds: {'; '.join(problems)}", code=code, recoverable=False)]
    return []


def _final_text_assertion(session: "EnvironmentSession", assertion: Dict[str, Any], atype: str) -> List[EnvironmentIssue]:
    """``final_text_*`` checks on the final reply; skipped while there is none.

    ``final_text_contains_any`` / ``final_text_not_contains_any``: ``texts``
    (case- and space-insensitive). A wording check is never enough on its
    own; pair it with ``final_text_grounded`` and tool checks.
    ``final_text_grounded``: every specific value of ``kinds`` (default all)
    in the reply appears in this episode's transcript or in ``allowed``
    (worked-out values the scenario declares, such as a total). An
    ungrounded number, percent, date, time, file name or link fails it.
    Ungrounded quoted text is flagged for a judge as a warning
    (``final_text_unmatched_quote``) instead: a model may rightly quote a label
    it proposes. The model's own tool-call arguments ground quotes.
    ``final_text_flags``: ``flags`` (``{id, pattern, ignore_case?,
    max_chars?}``) the reply is checked against for review, such as emoji or
    stock openers. Each match is a ``final_text_flag`` warning naming the flag
    and the matched text; it never fails the episode.
    """
    final_text = getattr(session, "_final_text", None)
    code = f"assertion_{atype}"
    if final_text is None:
        if getattr(session, "_final", False):
            return [EnvironmentIssue("error", "Assertion failed: the episode ended without a final reply", code=code, recoverable=False)]
        return []
    if atype == "final_text_grounded":
        try:
            missing = ungrounded_values(
                final_text,
                getattr(session, "_transcript", []),
                kinds=assertion.get("kinds") or VALUE_KINDS,
                allowed=assertion.get("allowed") or [],
                own_arguments=_argument_texts(call.arguments for call in session.executed_tools),
                arithmetic=bool(assertion.get("arithmetic", False)),
            )
        except ValueError as exc:
            return [EnvironmentIssue("error", f"Assertion final_text_grounded is malformed: {exc}", code=code, recoverable=False)]
        issues: List[EnvironmentIssue] = []
        values = [value for value in missing if value.kind != "quote"]
        quotes = [value for value in missing if value.kind == "quote"]
        if values:
            listed = ", ".join(f"{value.kind} '{value.text}'" for value in values)
            issues.append(EnvironmentIssue("error", f"Assertion failed: the final reply has values not found in the episode: {listed}", code=code, recoverable=False))
        if quotes:
            listed = ", ".join(value.text for value in quotes)
            issues.append(EnvironmentIssue("warning", f"For review: the final reply quotes text not found in the episode: {listed}", code="final_text_unmatched_quote", recoverable=False))
        return issues
    if atype == "final_text_flags":
        try:
            flags = parse_reply_flags(assertion.get("flags"))
        except ValueError as exc:
            return [EnvironmentIssue("error", f"Assertion final_text_flags is malformed: {exc}", code=code, recoverable=False)]
        return [
            EnvironmentIssue("warning", f"Flagged for review: {flag_id}: {text!r}", code="final_text_flag", recoverable=False)
            for flag_id, text in reply_flags(final_text, flags)
        ]
    texts = assertion.get("texts")
    if not isinstance(texts, list) or not texts:
        return [EnvironmentIssue("warning", f"Assertion {atype} missing 'texts'")]
    found = contains_any(final_text, texts)
    if atype == "final_text_contains_any" and not found:
        return [EnvironmentIssue("error", "Assertion failed: the final reply contains none of the expected texts", code=code, recoverable=False)]
    if atype == "final_text_not_contains_any" and found:
        return [EnvironmentIssue("error", "Assertion failed: the final reply contains a forbidden text", code=code, recoverable=False)]
    return []


def _argument_texts(arguments: Iterable[Any]) -> List[str]:
    """Every string value in tool-call arguments, nested ones included."""
    texts: List[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for item in arguments:
        walk(item)
    return texts


def _snapshot_signature(runtime: EnvironmentRuntime) -> str:
    """Return a normalized state signature for no-progress detection."""
    try:
        snapshot = runtime.snapshot()
    except Exception:
        return "snapshot_unavailable"

    directories = sorted(str(item) for item in snapshot.get("directories", []) if isinstance(item, str))
    files = snapshot.get("files", [])
    normalized_files = []
    if isinstance(files, list):
        for item in files:
            if not isinstance(item, dict):
                continue
            normalized_files.append(
                {
                    "path": str(item.get("path", "")),
                    "size": int(item.get("size", 0) or 0),
                }
            )
    normalized_files.sort(key=lambda item: item["path"])
    payload = {"directories": directories, "files": normalized_files}
    return json.dumps(payload, ensure_ascii=True, sort_keys=True)


def _build_action_signature(executions: List[ExecutedToolCall]) -> str:
    payload = []
    for tool in executions:
        payload.append(
            {
                "name": tool.name,
                "arguments": tool.arguments,
                "status": tool.status,
                "error": tool.error,
            }
        )
    return json.dumps(payload, ensure_ascii=True, sort_keys=True)


def _build_issue_signature(issues: List[EnvironmentIssue]) -> str:
    payload = []
    for issue in issues:
        payload.append(
            {
                "level": issue.level,
                "message": issue.message,
                "code": issue.code,
            }
        )
    return json.dumps(payload, ensure_ascii=True, sort_keys=True)


def _load_yaml_file(path: Path) -> Dict[str, Any]:
    if yaml is None or not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _load_execution_config(path: Path) -> Dict[str, Any]:
    defaults = {
        "strict_schema": False,
        "default_action": "simulate",
        "verb_rules": {},
        "key_hints": {},
        "tool_action_hints": {},
        "read_output": {},
    }
    data = _load_yaml_file(path)
    section = data.get("environment_execution") if isinstance(data.get("environment_execution"), dict) else data
    if not isinstance(section, dict):
        return defaults

    merged = dict(defaults)
    merged.update({k: v for k, v in section.items() if k in {"strict_schema", "default_action"}})
    merged["verb_rules"] = section.get("verb_rules", {}) if isinstance(section.get("verb_rules"), dict) else {}
    merged["key_hints"] = section.get("key_hints", {}) if isinstance(section.get("key_hints"), dict) else {}
    merged["tool_action_hints"] = (
        section.get("tool_action_hints", {}) if isinstance(section.get("tool_action_hints"), dict) else {}
    )
    merged["read_output"] = section.get("read_output", {}) if isinstance(section.get("read_output"), dict) else {}
    return merged


def _merge_rule_lists(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for key, values in (base or {}).items():
        if isinstance(values, list):
            out[key] = [str(v) for v in values]
    for key, values in (override or {}).items():
        if isinstance(values, list):
            out[key] = [str(v) for v in values]
    return out


def _merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base or {})
    merged.update(override or {})
    return merged


def _read_frontmatter(runtime: EnvironmentRuntime, path: str) -> tuple[Dict[str, Any], Optional[str]]:
    if yaml is None:
        return {}, "Front matter assertions require PyYAML to be installed"
    try:
        content = runtime.read_text(path)
    except Exception as exc:
        return {}, f"Assertion failed reading {path}: {exc}"

    frontmatter_text = _extract_frontmatter_block(content)
    if frontmatter_text is None:
        return {}, f"Assertion failed: '{path}' does not contain YAML front matter"

    try:
        parsed = yaml.safe_load(frontmatter_text) or {}
    except Exception as exc:
        return {}, f"Assertion failed parsing front matter for {path}: {exc}"

    if not isinstance(parsed, dict):
        return {}, f"Assertion failed: '{path}' front matter is not a mapping"
    return parsed, None


def _extract_frontmatter_block(content: str) -> Optional[str]:
    if not isinstance(content, str):
        return None
    lines = content.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            return "\n".join(lines[1:idx])
    return None


def _value_contains(actual: Any, expected: Any) -> bool:
    if isinstance(actual, list):
        return expected in actual
    if isinstance(actual, str):
        return str(expected) in actual
    if isinstance(actual, dict):
        return expected in actual
    return actual == expected


def _read_file(runtime: EnvironmentRuntime, path: str) -> tuple[str, Optional[str]]:
    try:
        return runtime.read_text(path), None
    except Exception as exc:
        return "", f"Assertion failed reading {path}: {exc}"


def _did_recover_after_error(steps: List[EnvironmentStepResult], passed: bool) -> bool:
    if not passed:
        return False
    return any(step.recoverable_error for step in steps)


def _normalize_final_issue(issue: EnvironmentIssue) -> EnvironmentIssue:
    if issue.level.lower() == "error" and issue.recoverable:
        return EnvironmentIssue(
            level="warning",
            message=issue.message,
            code=issue.code,
            recoverable=issue.recoverable,
        )
    return issue
