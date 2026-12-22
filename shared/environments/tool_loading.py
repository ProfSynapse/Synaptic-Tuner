"""On-demand tool loading for environment episodes.

An environment config may carry a ``tool_loading`` block. When it does, an
episode starts with a loader tool plus a few starting tools, and a short
catalogue of named tool groups. Calling the loader answers with the group's
real schemas; the group's tools become callable from the next assistant turn,
in that session only.

Everything here is driven by the config block: tool names, schemas, group
names, the loader's name and arguments, and every model-facing text and answer
layout.
Nothing is specific to one application. When the block is absent,
:meth:`ToolLoadingConfig.from_environment_config` returns ``None`` and callers
keep their existing behaviour.

Outcomes are recorded as structured events (see :data:`EVENT_KINDS`) and as
recoverable :class:`EnvironmentIssue` records with stable codes, so rewards and
judges can score wrong-group loads, needless loads, calls before a load and
wrong arguments separately.
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from .types import CallGateDecision, EnvironmentIssue, ExecutedToolCall

TOOL_LOADING_KEY = "tool_loading"
ISSUE_CODE_PREFIX = "tool_loading."

EVENT_LOAD = "load"
EVENT_WRONG_GROUP = "wrong_group"
EVENT_NEEDLESS_LOAD = "needless_load"
EVENT_CALL_BEFORE_LOAD = "call_before_load"
EVENT_WRONG_ARGUMENTS = "wrong_arguments"
EVENT_UNKNOWN_GROUP = "unknown_group"
EVENT_UNKNOWN_TOOL = "unknown_tool"

EVENT_KINDS: Tuple[str, ...] = (
    EVENT_LOAD,
    EVENT_WRONG_GROUP,
    EVENT_NEEDLESS_LOAD,
    EVENT_CALL_BEFORE_LOAD,
    EVENT_WRONG_ARGUMENTS,
    EVENT_UNKNOWN_GROUP,
    EVENT_UNKNOWN_TOOL,
)
# Kinds where the call did not run. They are recoverable errors: the model is
# told what to do and the episode continues.
BLOCKING_KINDS = frozenset({EVENT_CALL_BEFORE_LOAD, EVENT_WRONG_ARGUMENTS, EVENT_UNKNOWN_GROUP, EVENT_UNKNOWN_TOOL})
# Kinds where the load still happened but was a poor choice.
WARNING_KINDS = frozenset({EVENT_WRONG_GROUP, EVENT_NEEDLESS_LOAD})

# Extra per-episode counts derived at the end of an episode, next to the event
# counts: groups the task needed but the model never loaded, and tool calls
# beyond the scenario's best path. Rewards can weight them like event kinds.
COUNT_MISSING_LOAD = "missing_load"
COUNT_EXCESS_TOOL_CALLS = "excess_tool_calls"
COUNT_KEYS: Tuple[str, ...] = (*EVENT_KINDS, COUNT_MISSING_LOAD, COUNT_EXCESS_TOOL_CALLS)

DELIVERY_TOOL_RESULT = "tool_result"
DELIVERY_MESSAGE = "message"
# The request carries a real tool list: starting tools plus the loader (whose
# description is the catalogue), with each loaded group's tools appended from
# the next step. Results are compact JSON in tool-role messages.
DELIVERY_TOOL_LIST = "tool_list"
DELIVERIES = (DELIVERY_TOOL_RESULT, DELIVERY_MESSAGE, DELIVERY_TOOL_LIST)

DEFAULT_SIMULATED_OUTPUT = "simulated"

DEFAULT_CATALOGUE_TEMPLATE = (
    "Tools you can call now:\n"
    "{starting_tools}\n"
    "\n"
    "More tools are available in groups. To use a group, call {loader_name} with "
    "{loader_args_example}. Its tools can be called from your next turn.\n"
    "Tool groups:\n"
    "{groups}"
)
DEFAULT_GROUP_LINE_TEMPLATE = "- {group}: {description}"
DEFAULT_LOADED_TEMPLATE = (
    'Loaded tool group "{group}". These tools can be called from your next turn:\n'
    "{tools}"
)
DEFAULT_LOADED_ACK_TEMPLATE = 'Loaded tool group "{group}". Its tool schemas follow in the next message.'
DEFAULT_LOADED_MESSAGE_TEMPLATE = (
    'Tools loaded from group "{group}". They can be called from your next turn:\n'
    "{tools}"
)
DEFAULT_MESSAGES: Dict[str, str] = {
    "call_before_load": (
        'Tool "{tool}" is not loaded. It is in group "{group}". Call {loader_name} with '
        '{loader_args} first, then call "{tool}" on your next turn.'
    ),
    "loaded_this_turn": (
        'Tool "{tool}" is in group "{group}", which was loaded in this turn. '
        'Loaded tools can be called from your next turn, so call "{tool}" again then.'
    ),
    "unknown_tool": (
        'Tool "{tool}" does not exist. Tools you can call now: {callable_tools}. '
        "Groups you can load with {loader_name}: {groups_csv}."
    ),
    "unknown_group": (
        'Tool group "{group}" does not exist. Call {loader_name} with one of these groups: {groups_csv}.'
    ),
    "wrong_arguments": (
        'Arguments for "{tool}" do not match its schema: {problems}. Fix the arguments and call "{tool}" again.'
    ),
    "already_loaded": 'Tool group "{group}" is already loaded. Its tools can be called now.',
    # delivery: tool_list. {next} and {instruction} in the answers below;
    # {loader_args} is compact JSON there, e.g. {"group":"web"}.
    "tool_list_next": "Call these tools from your next step.",
    "tool_list_not_loaded": "This tool is not loaded. Call {loader_name} with {loader_args}, then call this tool again.",
    "tool_list_loaded_this_turn": "This tool's group was loaded in this step. Call this tool again from your next step.",
}
# What each message can use, besides {loader_name} and {groups_csv}.
_MESSAGE_PLACEHOLDERS: Dict[str, Tuple[str, ...]] = {
    "call_before_load": ("tool", "group", "loader_args"),
    "loaded_this_turn": ("tool", "group", "loader_args"),
    "unknown_tool": ("tool", "callable_tools"),
    "unknown_group": ("group",),
    "wrong_arguments": ("tool", "problems"),
    "already_loaded": ("group",),
    "tool_list_next": ("group",),
    "tool_list_not_loaded": ("tool", "group", "loader_args"),
    "tool_list_loaded_this_turn": ("tool", "group", "loader_args"),
}
DEFAULT_LOADER_DESCRIPTION_TEMPLATE = "{intro}\n{groups}"

# delivery: tool_list. What a tool-role message says when the tool itself did
# not answer. Each is a whole-message template an application can replace
# (``presentation.tool_list_answers``). Scoring uses the recorded events,
# statuses and issue codes, never these texts. (A ``final_text_grounded``
# check does accept a value they show, as it does any text the model saw.)
ANSWER_LOADED = "loaded"
ANSWER_ALREADY_LOADED = "already_loaded"
ANSWER_NOT_LOADED = "not_loaded"
ANSWER_UNKNOWN_TOOL = "unknown_tool"
ANSWER_INVALID_ARGUMENTS = "invalid_arguments"
ANSWER_TOOL_ERROR = "tool_error"
DEFAULT_TOOL_LIST_ANSWERS: Dict[str, str] = {
    ANSWER_LOADED: '{"outcome":"completed","result":{"group":{group_json},"tools":{tool_names_json},"next":{next_json}}}',
    ANSWER_ALREADY_LOADED: (
        '{"outcome":"completed","result":{"group":{group_json},"tools":{tool_names_json},'
        '"alreadyLoaded":true,"next":{next_json}}}'
    ),
    ANSWER_NOT_LOADED: (
        '{"outcome":"unavailable","error":"tool_not_loaded","group":{group_json},"instruction":{instruction_json}}'
    ),
    ANSWER_UNKNOWN_TOOL: '{"outcome":"unavailable","error":"unknown_tool"}',
    ANSWER_INVALID_ARGUMENTS: '{"outcome":"validation_failed","error":"invalid_arguments","problems":[{problems}]}',
    ANSWER_TOOL_ERROR: '{"outcome":"failed","error":"tool_error","message":{message_json}}',
}
# The built-in invalid_arguments answer when no problem can be named, as when
# an external command refused the arguments. It leaves the command's message
# out; a custom invalid_arguments template can show it with {message}.
DEFAULT_UNNAMED_PROBLEM_ANSWER = '{"outcome":"validation_failed","error":"invalid_arguments"}'
# One entry of {problems}; entries are joined with the separator.
DEFAULT_PROBLEM_TEMPLATE = '{"path":{path_json},"code":{code_json}}'
DEFAULT_PROBLEM_SEPARATOR = ","
DEFAULT_PROBLEM_LIMIT = 8

_SCHEMA_STYLES = {"openai", "plain"}
_JSON_LAYOUTS = {"lines", "array", "indented"}

_TOP_LEVEL_KEYS = {
    "enabled",
    "loader",
    "starting_tools",
    "loaded_groups",
    "groups",
    "tools",
    "expected_groups",
    "best_path",
    "presentation",
}
_BEST_PATH_KEYS = {"tool_calls"}
_LOADER_KEYS = {"name", "group_argument", "group_description", "description", "allow_multiple", "extra_parameters"}
_GROUP_KEYS = {"description", "tools"}
_TOOL_KEYS = {"description", "parameters", "simulated_output", "answers", "action"}
_ANSWER_KEYS = {"arguments", "output", "loads"}
_PRESENTATION_KEYS = {
    "delivery",
    "schema_style",
    "json_layout",
    "catalogue_template",
    "group_line_template",
    "loaded_template",
    "loaded_ack_template",
    "loaded_message_template",
    "loader_description_template",
    "messages",
    "tool_list_answers",
    "problem_template",
    "problem_separator",
    "problem_codes",
    "problem_limit",
}
# The deliveries that show each presentation text. Setting one that the
# chosen delivery never shows is an error, so no custom text is lost silently.
_SHOWN_IN: Dict[str, Tuple[str, ...]] = {
    "catalogue_template": (DELIVERY_TOOL_RESULT, DELIVERY_MESSAGE),
    "loaded_template": (DELIVERY_TOOL_RESULT,),
    "loaded_ack_template": (DELIVERY_MESSAGE,),
    "loaded_message_template": (DELIVERY_MESSAGE,),
    "loader_description_template": (DELIVERY_TOOL_LIST,),
    "tool_list_answers": (DELIVERY_TOOL_LIST,),
    "problem_template": (DELIVERY_TOOL_LIST,),
    "problem_separator": (DELIVERY_TOOL_LIST,),
    "problem_codes": (DELIVERY_TOOL_LIST,),
    "problem_limit": (DELIVERY_TOOL_LIST,),
    "messages.tool_list_next": (DELIVERY_TOOL_LIST,),
    "messages.tool_list_not_loaded": (DELIVERY_TOOL_LIST,),
    "messages.tool_list_loaded_this_turn": (DELIVERY_TOOL_LIST,),
}
# delivery: tool_list. The placeholder and the answers that carry each text.
_CARRIED_BY: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "messages.tool_list_next": ("next", (ANSWER_LOADED, ANSWER_ALREADY_LOADED)),
    "messages.tool_list_not_loaded": ("instruction", (ANSWER_NOT_LOADED,)),
    "messages.tool_list_loaded_this_turn": ("instruction", (ANSWER_NOT_LOADED,)),
    "messages.already_loaded": ("message", (ANSWER_ALREADY_LOADED,)),
    "messages.call_before_load": ("message", (ANSWER_NOT_LOADED,)),
    "messages.loaded_this_turn": ("message", (ANSWER_NOT_LOADED,)),
    "messages.unknown_tool": ("message", (ANSWER_UNKNOWN_TOOL,)),
    "messages.unknown_group": ("message", (ANSWER_INVALID_ARGUMENTS,)),
    "messages.wrong_arguments": ("message", (ANSWER_INVALID_ARGUMENTS,)),
    "problem_template": ("problems", (ANSWER_INVALID_ARGUMENTS,)),
    "problem_separator": ("problems", (ANSWER_INVALID_ARGUMENTS,)),
    "problem_codes": ("problems", (ANSWER_INVALID_ARGUMENTS,)),
    "problem_limit": ("problems", (ANSWER_INVALID_ARGUMENTS,)),
}
_EXECUTOR_KEY_MARKERS = ("executor", "command", "argv")


class ToolLoadingConfigError(ValueError):
    """The ``tool_loading`` block is malformed. The message names the bad key."""


@dataclass(frozen=True)
class ToolAnswer:
    """A simulated answer used when a call's arguments include every ``arguments`` value.

    ``loads`` names groups that a successful call also loads (as an
    application's skill activation can load the tools the skill needs).
    """

    arguments: Mapping[str, Any]
    output: str
    loads: Tuple[str, ...] = ()

    def matches(self, arguments: Mapping[str, Any]) -> bool:
        return all(key in arguments and arguments[key] == value for key, value in self.arguments.items())


@dataclass(frozen=True)
class ToolSpec:
    """One scenario-supplied tool."""

    name: str
    description: str
    parameters: Mapping[str, Any]
    simulated_output: Optional[str] = None
    action: Optional[str] = None
    # Checked in order; the first match answers, else ``simulated_output``.
    answers: Tuple[ToolAnswer, ...] = ()

    def answer_for(self, arguments: Mapping[str, Any]) -> Optional[ToolAnswer]:
        return next((answer for answer in self.answers if answer.matches(arguments)), None)


@dataclass(frozen=True)
class ToolGroup:
    name: str
    description: str
    tools: Tuple[str, ...]


@dataclass(frozen=True)
class LoaderSpec:
    name: str
    group_argument: str
    description: str
    allow_multiple: bool
    extra_parameters: Mapping[str, Any]
    # The group argument's own description in the loader's schema.
    group_description: Optional[str] = None

    def parameters_schema(self) -> Dict[str, Any]:
        group_schema: Dict[str, Any] = {"type": "string", "minLength": 1}
        if self.allow_multiple:
            group_schema = {
                "anyOf": [
                    {"type": "string", "minLength": 1},
                    {"type": "array", "items": {"type": "string", "minLength": 1}, "minItems": 1},
                ]
            }
        properties: Dict[str, Any] = {
            self.group_argument: {**group_schema, "description": self.group_description or "Name of the tool group to load."}
        }
        properties.update(dict(self.extra_parameters))
        return {
            "type": "object",
            "properties": properties,
            "required": [self.group_argument],
            "additionalProperties": False,
        }


@dataclass(frozen=True)
class Presentation:
    delivery: str = DELIVERY_TOOL_RESULT
    schema_style: str = "openai"
    json_layout: str = "lines"
    catalogue_template: str = DEFAULT_CATALOGUE_TEMPLATE
    group_line_template: str = DEFAULT_GROUP_LINE_TEMPLATE
    loaded_template: str = DEFAULT_LOADED_TEMPLATE
    loaded_ack_template: str = DEFAULT_LOADED_ACK_TEMPLATE
    loaded_message_template: str = DEFAULT_LOADED_MESSAGE_TEMPLATE
    # delivery: tool_list. The loader's description: {intro} is
    # loader.description, {groups} one group_line_template line per group.
    loader_description_template: str = DEFAULT_LOADER_DESCRIPTION_TEMPLATE
    messages: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_MESSAGES))
    # delivery: tool_list. Only the answers the application replaces; the rest
    # use DEFAULT_TOOL_LIST_ANSWERS.
    tool_list_answers: Mapping[str, str] = field(default_factory=dict)
    problem_template: str = DEFAULT_PROBLEM_TEMPLATE
    problem_separator: str = DEFAULT_PROBLEM_SEPARATOR
    # JSON Schema keyword -> the application's own word for {code}.
    problem_codes: Mapping[str, str] = field(default_factory=dict)
    problem_limit: int = DEFAULT_PROBLEM_LIMIT


@dataclass(frozen=True)
class ToolLoadingConfig:
    """Parsed and validated ``tool_loading`` block."""

    loader: LoaderSpec
    starting_tools: Tuple[str, ...]
    groups: Mapping[str, ToolGroup]
    tools: Mapping[str, ToolSpec]
    expected_groups: Optional[Tuple[str, ...]]
    presentation: Presentation
    # Tool calls (loads included) in the scenario's best path, counted from
    # the first live turn. ``None`` when the scenario does not state one.
    best_path_tool_calls: Optional[int] = None
    # Groups an earlier part of the conversation loaded, before anything the
    # episode shows.
    loaded_groups: Tuple[str, ...] = ()

    # -- construction -----------------------------------------------------

    @classmethod
    def from_environment_config(cls, environment_config: Optional[Mapping[str, Any]]) -> Optional["ToolLoadingConfig"]:
        """Parse the block from an environment config; ``None`` when absent or disabled."""
        if not isinstance(environment_config, Mapping):
            return None
        raw = environment_config.get(TOOL_LOADING_KEY)
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise ToolLoadingConfigError("tool_loading must be a mapping")
        if raw.get("enabled", True) is False:
            return None
        return cls.from_mapping(raw)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "ToolLoadingConfig":
        _reject_unknown_keys(raw, _TOP_LEVEL_KEYS, "tool_loading")
        enabled = raw.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ToolLoadingConfigError("tool_loading.enabled must be true or false")

        tools = _parse_tools(raw.get("tools"))
        loader = _parse_loader(raw.get("loader"))
        if loader.name in tools:
            raise ToolLoadingConfigError(
                f"tool_loading.loader.name '{loader.name}' collides with a tool in tool_loading.tools"
            )
        starting = _string_list(raw.get("starting_tools", []), "tool_loading.starting_tools")
        groups = _parse_groups(raw.get("groups"))

        # A tool may belong to several groups (for example a page reader that
        # both a web group and a documents group load); owner is the first.
        owner: Dict[str, str] = {}
        for group in groups.values():
            for tool in group.tools:
                owner.setdefault(tool, group.name)
        for tool in starting:
            if tool in owner:
                raise ToolLoadingConfigError(
                    f"tool '{tool}' is a starting tool and also in group '{owner[tool]}'; list it in one place"
                )
        if loader.name in owner or loader.name in starting:
            raise ToolLoadingConfigError(f"the loader '{loader.name}' must not be listed as a tool")
        for tool in list(starting) + list(owner):
            if tool not in tools:
                raise ToolLoadingConfigError(f"tool '{tool}' has no schema in tool_loading.tools")
        for spec in tools.values():
            for index, answer in enumerate(spec.answers):
                for name in answer.loads:
                    if name not in groups:
                        raise ToolLoadingConfigError(
                            f"tool_loading.tools.{spec.name}.answers[{index}].loads names unknown group '{name}'"
                        )

        loaded = _string_list(raw.get("loaded_groups", []), "tool_loading.loaded_groups")
        for name in loaded:
            if name not in groups:
                raise ToolLoadingConfigError(f"tool_loading.loaded_groups names unknown group '{name}'")

        expected_raw = raw.get("expected_groups")
        expected: Optional[Tuple[str, ...]] = None
        if expected_raw is not None:
            expected = tuple(_string_list(expected_raw, "tool_loading.expected_groups"))
            for name in expected:
                if name not in groups:
                    raise ToolLoadingConfigError(f"tool_loading.expected_groups names unknown group '{name}'")

        presentation = _parse_presentation(raw.get("presentation"))
        if presentation.delivery == DELIVERY_TOOL_LIST and loader.allow_multiple:
            raise ToolLoadingConfigError(
                "tool_loading.loader.allow_multiple must be false: tool_list delivery loads one group per call"
            )
        config = cls(
            loader=loader,
            starting_tools=tuple(starting),
            groups=groups,
            tools=tools,
            expected_groups=expected,
            presentation=presentation,
            best_path_tool_calls=_parse_best_path(raw.get("best_path")),
            loaded_groups=tuple(loaded),
        )
        if config.tool_list_delivery:
            _check_tool_list_templates(config)
        return config

    # -- lookups ----------------------------------------------------------

    def group_of(self, tool_name: str) -> Optional[str]:
        """The first group (in config order) that lists the tool."""
        for group in self.groups.values():
            if tool_name in group.tools:
                return group.name
        return None

    def groups_containing(self, tool_name: str) -> List[str]:
        return [group.name for group in self.groups.values() if tool_name in group.tools]

    @property
    def tool_list_delivery(self) -> bool:
        return self.presentation.delivery == DELIVERY_TOOL_LIST

    def tool_list_loader(self) -> ToolSpec:
        """The loader as listed in a tool_list request: catalogue description, enum argument."""
        lines = [
            _fill(self.presentation.group_line_template, {"group": group.name, "description": group.description})
            for group in self.groups.values()
        ]
        description = _fill(
            self.presentation.loader_description_template,
            {"intro": self.loader.description, "groups": "\n".join(lines)},
        )
        group_schema: Dict[str, Any] = {"type": "string", "enum": list(self.groups)}
        if self.loader.group_description:
            group_schema["description"] = self.loader.group_description
        properties: Dict[str, Any] = {self.loader.group_argument: group_schema}
        properties.update(json.loads(json.dumps(dict(self.loader.extra_parameters))))
        parameters = {
            "type": "object",
            "properties": properties,
            "required": [self.loader.group_argument],
            "additionalProperties": False,
        }
        return ToolSpec(name=self.loader.name, description=description, parameters=parameters)

    def tool_list_specs(self, names: Sequence[str]) -> List[Dict[str, Any]]:
        """OpenAI function schemas for a tool_list request, in the given order."""
        specs = [self.tool_list_loader() if name == self.loader.name else self.tools[name] for name in names]
        return [_tool_payload(spec, "openai") for spec in specs]

    def compact_loader_args(self, group: str) -> str:
        return json.dumps({self.loader.group_argument: group}, ensure_ascii=False, separators=(",", ":"))

    def loader_tool(self) -> ToolSpec:
        return ToolSpec(
            name=self.loader.name,
            description=self.loader.description,
            parameters=self.loader.parameters_schema(),
        )

    def argument_schemas(self) -> Dict[str, Dict[str, Any]]:
        """Argument schema of every tool, loaded or not, to read calls written as plain text."""
        loader = self.loader.parameters_schema()
        # With the group names listed, a list of groups can't be taken for one name.
        group = loader["properties"][self.loader.group_argument]
        group.get("anyOf", [group])[0]["enum"] = list(self.groups)
        return {self.loader.name: loader, **{name: spec.parameters for name, spec in self.tools.items()}}

    def all_tool_names(self) -> List[str]:
        names = [self.loader.name, *self.starting_tools]
        for group in self.groups.values():
            names.extend(group.tools)
        return names

    def action_hints(self) -> Dict[str, str]:
        """Runtime action hints declared on scenario tools (tool name -> action)."""
        return {name: spec.action for name, spec in self.tools.items() if spec.action}

    # -- rendering --------------------------------------------------------

    def render_tools(self, names: Sequence[str]) -> str:
        specs = [self.loader_tool() if name == self.loader.name else self.tools[name] for name in names]
        rendered = [_tool_payload(spec, self.presentation.schema_style) for spec in specs]
        layout = self.presentation.json_layout
        if layout == "array":
            return json.dumps(rendered, ensure_ascii=False)
        if layout == "indented":
            return json.dumps(rendered, ensure_ascii=False, indent=2)
        return "\n".join(json.dumps(item, ensure_ascii=False) for item in rendered)

    def loader_args_example(self, group: str = "<group>") -> str:
        return json.dumps({self.loader.group_argument: group}, ensure_ascii=False)

    def render_catalogue(self) -> str:
        """Model-facing catalogue: tools callable at the start (with schemas) plus one line per group."""
        callable_now = [self.loader.name, *self.starting_tools]
        for name in self.loaded_groups:
            callable_now.extend(self.groups[name].tools)
        group_lines = [
            _fill(self.presentation.group_line_template, {"group": group.name, "description": group.description})
            for group in self.groups.values()
        ]
        return _fill(
            self.presentation.catalogue_template,
            {
                "starting_tools": self.render_tools(list(dict.fromkeys(callable_now))),
                "loader_name": self.loader.name,
                "group_argument": self.loader.group_argument,
                "loader_args_example": self.loader_args_example(),
                "groups": "\n".join(group_lines),
                "groups_csv": ", ".join(self.groups),
            },
        )

    def render_loaded(self, group: str, template: str) -> str:
        group_spec = self.groups[group]
        return _fill(
            template,
            {
                "group": group,
                "description": group_spec.description,
                "tools": self.render_tools(group_spec.tools),
                "tool_names_csv": ", ".join(group_spec.tools),
            },
        )

    def message(self, key: str, values: Mapping[str, str]) -> str:
        base = {
            "loader_name": self.loader.name,
            "groups_csv": ", ".join(self.groups),
        }
        # The names in a call, and a schema problem that quotes its arguments.
        run_time = {name: value for name, value in values.items() if name in {"tool", "group", "problems"}}
        base.update({name: value for name, value in values.items() if name not in run_time})
        return _fill(self.presentation.messages[key], base, run_time)

    def tool_list_answer(self, answer: str, **details: Any) -> str:
        """The tool-role text for one answer (tool_list delivery); see :meth:`answer_values`."""
        template = self.presentation.tool_list_answers.get(answer)
        if template is None:
            template = DEFAULT_TOOL_LIST_ANSWERS[answer]
            if answer == ANSWER_INVALID_ARGUMENTS and not details.get("problems"):
                template = DEFAULT_UNNAMED_PROBLEM_ANSWER
        return _render(template, self.answer_values(answer, **details))

    def answer_values(
        self,
        answer: str,
        *,
        callable_tools: Sequence[str] = (),
        tool: str = "",
        group: str = "",
        message: str = "",
        problems: Sequence[Mapping[str, str]] = (),
        loaded_this_turn: bool = False,
    ) -> Dict[str, str]:
        """Every placeholder one answer's template may use, with its value.

        ``message`` is the text recorded for the call (a ``messages`` entry, or
        what an external command or the runtime said).
        """
        texts = {
            "loader_name": self.loader.name,
            "group_argument": self.loader.group_argument,
            "groups_csv": ", ".join(self.groups),
            "callable_tools": ", ".join(callable_tools),
        }
        lists = {"groups_json": list(self.groups), "callable_tools_json": list(callable_tools)}
        if answer in (ANSWER_LOADED, ANSWER_ALREADY_LOADED):
            names = self.groups[group].tools
            texts["tools"] = self.render_tools(names)
            texts["tool_names_csv"] = ", ".join(names)
            texts["next"] = self.message("tool_list_next", {"group": group})
            lists["tool_names_json"] = list(names)
        else:
            texts["tool"] = tool
        if answer != ANSWER_LOADED:
            texts["message"] = message
        if answer in (ANSWER_LOADED, ANSWER_ALREADY_LOADED, ANSWER_NOT_LOADED):
            texts["group"] = group
            texts["description"] = self.groups[group].description
        if answer == ANSWER_NOT_LOADED:
            texts["loader_args"] = self.compact_loader_args(group)
            texts["instruction"] = self.message(
                "tool_list_loaded_this_turn" if loaded_this_turn else "tool_list_not_loaded",
                {"tool": tool, "group": group, "loader_args": texts["loader_args"]},
            )
        if answer == ANSWER_INVALID_ARGUMENTS:
            texts["problems"] = self.render_problems(problems)
        return {**_with_json(texts), **{key: _compact(value) for key, value in lists.items()}}

    def render_problems(self, problems: Sequence[Mapping[str, str]]) -> str:
        presentation = self.presentation
        return presentation.problem_separator.join(
            _render(
                presentation.problem_template,
                _with_json({"path": item["path"], "code": presentation.problem_codes.get(item["code"], item["code"])}),
            )
            for item in problems[: presentation.problem_limit]
        )


@dataclass
class ToolLoadingEvent:
    kind: str
    turn_index: int
    tool: str
    group: Optional[str] = None
    message: Optional[str] = None
    history: bool = False

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"kind": self.kind, "turn_index": self.turn_index, "tool": self.tool}
        if self.group is not None:
            payload["group"] = self.group
        if self.message is not None:
            payload["message"] = self.message
        if self.history:
            payload["history"] = True
        return payload


class ToolLoadingSession:
    """Per-episode load state and call gate.

    ``begin_turn`` / ``end_turn`` bracket one assistant response. Loads made in
    a turn are pending until ``end_turn`` commits them, so loaded tools are
    callable from the next turn.

    A mid-conversation episode starts with the config's ``loaded_groups``
    loaded, then replays any scripted earlier turns
    (``begin_turn(0, history=True)``). Together they set the start state
    (``start_loaded``). Loads in the replayed turns are never judged against
    ``expected_groups`` and are kept in ``history_events``, apart from the
    scored ``events``.
    """

    def __init__(self, config: ToolLoadingConfig):
        self.config = config
        self.loaded: List[str] = list(config.loaded_groups)
        self.pending: List[str] = []
        self.events: List[ToolLoadingEvent] = []
        self.history_events: List[ToolLoadingEvent] = []
        # Groups already loaded when the first live turn starts.
        self.start_loaded: List[str] = list(config.loaded_groups)
        self.in_history = False
        self.turn_index = 0
        self._turn_event_start = 0
        self._pending_messages: List[str] = []
        # Optional operator-enabled command that runs authorized calls to
        # scenario tools (ExternalToolExecutor). Set by the environment
        # session from the validator, never from environment config.
        self.executor: Any = None

    @classmethod
    def from_environment_config(cls, environment_config: Optional[Mapping[str, Any]]) -> Optional["ToolLoadingSession"]:
        config = ToolLoadingConfig.from_environment_config(environment_config)
        return None if config is None else cls(config)

    # -- turn bracketing ----------------------------------------------------

    def begin_turn(self, turn_index: int, *, history: bool = False) -> None:
        if history and self.events:
            raise RuntimeError("earlier turns must be replayed before the first live turn")
        self.in_history = history
        self.turn_index = turn_index
        self._turn_event_start = len(self.events)
        self.pending = []
        self._pending_messages = []

    def end_turn(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
        """Commit this turn's loads. Returns ``(turn events, context messages)``."""
        for group in self.pending:
            if group not in self.loaded:
                self.loaded.append(group)
        self.pending = []
        if self.in_history:
            self.start_loaded = list(self.loaded)
            self.in_history = False
        context = [{"role": "user", "content": text} for text in self._pending_messages]
        self._pending_messages = []
        turn_events = [event.to_dict() for event in self.events[self._turn_event_start:]]
        return turn_events, context

    # -- state --------------------------------------------------------------

    def callable_tools(self) -> List[str]:
        names = [self.config.loader.name, *self.config.starting_tools]
        for group in self.loaded:
            names.extend(self.config.groups[group].tools)
        return list(dict.fromkeys(names))

    def tool_list(self) -> Optional[List[Dict[str, Any]]]:
        """The request's tool list (tool_list delivery), else ``None``.

        Starting tools, then the loader, then each loaded group's tools in load
        order. A tool already listed keeps its place; nothing is duplicated.
        """
        if not self.config.tool_list_delivery:
            return None
        names = [*self.config.starting_tools, self.config.loader.name]
        for group in self.loaded:
            names.extend(self.config.groups[group].tools)
        return self.config.tool_list_specs(list(dict.fromkeys(names)))

    def signature(self) -> str:
        return json.dumps(sorted(self.loaded))

    def summary(self, executed_tools: Sequence[ExecutedToolCall]) -> Dict[str, Any]:
        """Episode summary. ``executed_tools`` are the live tool calls, blocked and failed ones included."""
        counts = {kind: 0 for kind in EVENT_KINDS}
        for event in self.events:
            counts[event.kind] += 1
        summary: Dict[str, Any] = {
            "loaded_groups": list(self.loaded),
            "expected_groups": None if self.config.expected_groups is None else list(self.config.expected_groups),
            "counts": counts,
            "events": [event.to_dict() for event in self.events],
        }
        if self.history_events or self.start_loaded:
            summary["start_loaded_groups"] = list(self.start_loaded)
            ran = {call.name for call in executed_tools if call.status == "ok"}
            summary["start_groups_used"] = [
                group for group in self.start_loaded if not ran.isdisjoint(self.config.groups[group].tools)
            ]
            summary["history_events"] = [event.to_dict() for event in self.history_events]
        efficiency = self._efficiency(counts, len(executed_tools))
        if efficiency is not None:
            summary["efficiency"] = efficiency
        return summary

    def _efficiency(self, counts: Mapping[str, int], tool_calls: int) -> Optional[Dict[str, Any]]:
        """How close the live turns came to the scenario's best path.

        Needs ``expected_groups`` or ``best_path``. Groups loaded before the
        first live turn are never required again: loading one is a needless
        load, and the best path does not count it.
        """
        expected = self.config.expected_groups
        best = self.config.best_path_tool_calls
        if expected is None and best is None:
            return None
        efficiency: Dict[str, Any] = {
            "extra_loads": counts[EVENT_WRONG_GROUP] + counts[EVENT_NEEDLESS_LOAD],
            "blocked_calls": sum(counts[kind] for kind in BLOCKING_KINDS),
        }
        if expected is not None:
            required = [group for group in expected if group not in self.start_loaded]
            efficiency["required_loads"] = required
            efficiency["missing_loads"] = [group for group in required if group not in self.loaded]
        if best is not None:
            efficiency["tool_calls"] = tool_calls
            efficiency["best_tool_calls"] = best
            efficiency["excess_tool_calls"] = max(0, tool_calls - best)
            if tool_calls <= best:
                efficiency["score"] = 1.0
            else:
                efficiency["score"] = round(best / tool_calls, 4)
        return efficiency

    # -- the gate -------------------------------------------------------------

    def gate(self, name: str, arguments: Mapping[str, Any], unreadable: Optional[str] = None) -> CallGateDecision:
        """Decide one concrete tool call. Always returns a decision when enabled.

        ``unreadable`` says why the call's arguments could not be read. Such a
        call never runs and counts as one with wrong arguments.
        """
        args = dict(arguments) if isinstance(arguments, Mapping) else {}
        if name == self.config.loader.name:
            if unreadable:
                return self._unreadable(name, unreadable, group=None)
            return self._handle_loader(name, args)

        spec = self.config.tools.get(name)
        groups = self.config.groups_containing(name)
        if spec is None or (not groups and name not in self.config.starting_tools):
            message = self.config.message(
                "unknown_tool",
                {"tool": name, "callable_tools": ", ".join(self.callable_tools())},
            )
            return self._blocked(name, args, EVENT_UNKNOWN_TOOL, message, group=None, status="blocked")

        loaded_groups = [group for group in groups if group in self.loaded]
        if groups and not loaded_groups:
            pending_groups = [group for group in groups if group in self.pending]
            group = pending_groups[0] if pending_groups else groups[0]
            key = "loaded_this_turn" if pending_groups else "call_before_load"
            message = self.config.message(
                key,
                {"tool": name, "group": group, "loader_args": self.config.loader_args_example(group)},
            )
            return self._blocked(
                name, args, EVENT_CALL_BEFORE_LOAD, message, group=group, status="blocked",
                loaded_this_turn=bool(pending_groups),
            )
        group = loaded_groups[0] if loaded_groups else None

        if unreadable:
            return self._unreadable(name, unreadable, group=group)
        problems = _schema_problems(spec.parameters, args)
        if problems:
            message = self.config.message("wrong_arguments", {"tool": name, "problems": problems})
            return self._blocked(
                name, args, EVENT_WRONG_ARGUMENTS, message, group=group, status="error",
                problem_list=_problem_list(spec.parameters, args),
            )

        if self.executor is not None and self.executor.handles(name):
            return self._run_external(name, args, group)
        if spec.action:
            # Runs through the executor's runtime action mapping (action hints).
            return CallGateDecision(authorized=True, group=group)
        answer = spec.answer_for(args)
        if answer is not None:
            output = answer.output
        else:
            output = spec.simulated_output if spec.simulated_output is not None else DEFAULT_SIMULATED_OUTPUT
        if answer is not None and answer.loads:
            output = self._load_from_answer(name, answer.loads, output)
        record = ExecutedToolCall(name=name, arguments=args, status="ok", output=output, recoverable=False)
        return CallGateDecision(record=record, authorized=True, group=group)

    def _load_from_answer(self, tool: str, groups: Sequence[str], output: str) -> str:
        """Load the groups a tool's answer names, as a loader call would.

        They become callable from the next turn. Each new one is a ``load``
        event for ``tool``; one already loaded is left alone and never counted
        as a needless load, because the model chose the tool, not the group.
        The answer's own text is the model's result, plus each group's schemas
        in ``tool_result`` delivery or a context message in ``message``
        delivery; in ``tool_list`` delivery the request's tool list grows.
        """
        presentation = self.config.presentation
        texts = [output]
        for group in dict.fromkeys(groups):
            if group in self.loaded or group in self.pending:
                continue
            self.pending.append(group)
            self._record(EVENT_LOAD, tool, group, None, level=None)
            if presentation.delivery == DELIVERY_MESSAGE:
                self._pending_messages.append(self.config.render_loaded(group, presentation.loaded_message_template))
            elif presentation.delivery == DELIVERY_TOOL_RESULT:
                texts.append(self.config.render_loaded(group, presentation.loaded_template))
        return "\n\n".join(texts)

    def _run_external(self, name: str, args: Dict[str, Any], group: Optional[str]) -> CallGateDecision:
        reply = self.executor.run(
            tool=name,
            arguments=args,
            group=group,
            loaded_groups=list(self.loaded),
            turn_index=self.turn_index,
        )
        if reply.status == "ok":
            record = ExecutedToolCall(name=name, arguments=args, status="ok", output=reply.output or "", recoverable=False)
            return CallGateDecision(record=record, authorized=True, group=group)
        if reply.classification == EVENT_WRONG_ARGUMENTS:
            issue = self._record(EVENT_WRONG_ARGUMENTS, name, group, reply.error, level="error")
        else:
            issue = EnvironmentIssue("error", reply.error, code=ISSUE_CODE_PREFIX + "tool_error", recoverable=True)
        record = ExecutedToolCall(name=name, arguments=args, status="error", error=reply.error, recoverable=True)
        if self.config.tool_list_delivery:
            if reply.classification == EVENT_WRONG_ARGUMENTS:
                # The command refused the arguments without naming problems
                # (for example a limit the sent schema does not state).
                record.model_content = self._answer(ANSWER_INVALID_ARGUMENTS, tool=name, message=reply.error)
            else:
                record.model_content = self._answer(ANSWER_TOOL_ERROR, tool=name, message=reply.error)
        return CallGateDecision(record=record, issues=[issue], authorized=True, group=group)

    def _unreadable(self, name: str, why: str, *, group: Optional[str]) -> CallGateDecision:
        message = self.config.message("wrong_arguments", {"tool": name, "problems": why})
        return self._blocked(
            name, {}, EVENT_WRONG_ARGUMENTS, message, group=group, status="error",
            # The arguments as a whole are not the object the schema asks for.
            problem_list=[{"path": "", "code": "type"}],
        )

    def _handle_loader(self, name: str, args: Dict[str, Any]) -> CallGateDecision:
        loader = self.config.loader
        if self.config.tool_list_delivery:
            # The model sees the loader with an enum of group names, so the
            # argument check catches an unknown group first, as the request's
            # own schema would. It is still scored as unknown_group.
            schema = dict(self.config.tool_list_loader().parameters)
            problems = _schema_problems(schema, args)
            if problems:
                problem_list = _problem_list(schema, args)
                group_pointer = "/" + loader.group_argument
                if problem_list == [{"path": group_pointer, "code": "enum"}]:
                    group = str(args.get(loader.group_argument))
                    message = self.config.message("unknown_group", {"group": group})
                    return self._blocked(
                        name, args, EVENT_UNKNOWN_GROUP, message, group=group, status="error", problem_list=problem_list
                    )
                message = self.config.message("wrong_arguments", {"tool": name, "problems": problems})
                return self._blocked(
                    name, args, EVENT_WRONG_ARGUMENTS, message, group=None, status="error", problem_list=problem_list
                )
        problems = _schema_problems(loader.parameters_schema(), args)
        if problems:
            message = self.config.message("wrong_arguments", {"tool": name, "problems": problems})
            return self._blocked(name, args, EVENT_WRONG_ARGUMENTS, message, group=None, status="error")

        raw_groups = args[loader.group_argument]
        requested = [raw_groups] if isinstance(raw_groups, str) else list(raw_groups)
        unknown = [group for group in requested if group not in self.config.groups]
        if unknown:
            message = self.config.message("unknown_group", {"group": unknown[0]})
            return self._blocked(name, args, EVENT_UNKNOWN_GROUP, message, group=unknown[0], status="error")

        outputs: List[str] = []
        issues: List[EnvironmentIssue] = []
        expected = self.config.expected_groups
        presentation = self.config.presentation
        model_content: Optional[str] = None
        for group in dict.fromkeys(requested):
            if group in self.loaded or group in self.pending:
                text = self.config.message("already_loaded", {"group": group})
                outputs.append(text)
                issues.append(self._record(EVENT_NEEDLESS_LOAD, name, group, text, level="warning"))
                if self.config.tool_list_delivery:
                    model_content = self._answer(ANSWER_ALREADY_LOADED, group=group, message=text)
                continue
            available = set(self.callable_tools())
            for pending in self.pending:
                available.update(self.config.groups[pending].tools)
            redundant = all(tool in available for tool in self.config.groups[group].tools)
            self.pending.append(group)
            if redundant:
                issues.append(self._record(EVENT_NEEDLESS_LOAD, name, group, f'Every tool in group "{group}" was already available.', level="warning"))
            elif self.in_history:
                # Earlier turns set the start state; they are not judged
                # against what the live task needs.
                self._record(EVENT_LOAD, name, group, None, level=None)
            elif expected is not None and len(expected) == 0:
                issues.append(self._record(EVENT_NEEDLESS_LOAD, name, group, f'Group "{group}" was not needed for this task.', level="warning"))
            elif expected is not None and group not in expected:
                issues.append(self._record(EVENT_WRONG_GROUP, name, group, f'Group "{group}" is not one this task needs.', level="warning"))
            else:
                self._record(EVENT_LOAD, name, group, None, level=None)
            if self.config.tool_list_delivery:
                model_content = self._answer(ANSWER_LOADED, group=group)
            if presentation.delivery == DELIVERY_MESSAGE:
                outputs.append(self.config.render_loaded(group, presentation.loaded_ack_template))
                self._pending_messages.append(self.config.render_loaded(group, presentation.loaded_message_template))
            else:
                outputs.append(self.config.render_loaded(group, presentation.loaded_template))

        record = ExecutedToolCall(name=name, arguments=args, status="ok", output="\n\n".join(outputs), recoverable=False)
        if self.config.tool_list_delivery:
            record.output = model_content
            record.model_content = model_content
        return CallGateDecision(record=record, issues=issues, authorized=True)

    def _answer(self, answer: str, **details: Any) -> str:
        return self.config.tool_list_answer(answer, callable_tools=self.callable_tools(), **details)

    def answer_runtime_errors(self, records: Sequence[ExecutedToolCall]) -> None:
        """Give calls that failed outside the gate the application's ``tool_error`` layout.

        These are failures of a runtime action, for example a missing file.
        Without a custom template the records are left alone and
        :func:`tool_message_content` renders the built-in answer.
        """
        if ANSWER_TOOL_ERROR not in self.config.presentation.tool_list_answers:
            return
        for record in records:
            if record.status != "ok" and record.model_content is None:
                record.model_content = self._answer(
                    ANSWER_TOOL_ERROR, tool=record.name, message=record.error or record.status
                )

    def _blocked(
        self,
        name: str,
        args: Dict[str, Any],
        kind: str,
        message: str,
        *,
        group: Optional[str],
        status: str,
        loaded_this_turn: bool = False,
        problem_list: Optional[List[Dict[str, str]]] = None,
    ) -> CallGateDecision:
        issue = self._record(kind, name, group, message, level="error")
        record = ExecutedToolCall(name=name, arguments=args, status=status, error=message, recoverable=True)
        if self.config.tool_list_delivery:
            if kind == EVENT_UNKNOWN_TOOL:
                record.model_content = self._answer(ANSWER_UNKNOWN_TOOL, tool=name, message=message)
            elif kind == EVENT_CALL_BEFORE_LOAD:
                record.model_content = self._answer(
                    ANSWER_NOT_LOADED, tool=name, group=group, message=message, loaded_this_turn=loaded_this_turn
                )
            else:
                # Wrong arguments, or an unknown group (the loader's enum catches it).
                record.model_content = self._answer(
                    ANSWER_INVALID_ARGUMENTS, tool=name, message=message, problems=problem_list or ()
                )
        return CallGateDecision(record=record, issues=[issue])

    def _record(
        self,
        kind: str,
        tool: str,
        group: Optional[str],
        message: Optional[str],
        *,
        level: Optional[str],
    ) -> Optional[EnvironmentIssue]:
        event = ToolLoadingEvent(
            kind=kind, turn_index=self.turn_index, tool=tool, group=group, message=message, history=self.in_history
        )
        (self.history_events if self.in_history else self.events).append(event)
        if level is None:
            return None
        return EnvironmentIssue(level, message or kind, code=ISSUE_CODE_PREFIX + kind, recoverable=True)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


def _reject_unknown_keys(raw: Mapping[str, Any], allowed: Iterable[str], where: str) -> None:
    allowed_set = set(allowed)
    for key in raw:
        if key in allowed_set:
            continue
        lowered = str(key).lower()
        if any(marker in lowered for marker in _EXECUTOR_KEY_MARKERS):
            raise ToolLoadingConfigError(
                f"{where}.{key} is not allowed: command execution can only be enabled by the person "
                "running generation or training (CLI or settings), never from scenario or generated content"
            )
        raise ToolLoadingConfigError(f"{where}.{key} is not a recognised key (allowed: {', '.join(sorted(allowed_set))})")


def _string_list(value: Any, where: str) -> List[str]:
    if not isinstance(value, list):
        raise ToolLoadingConfigError(f"{where} must be a list of names")
    names: List[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ToolLoadingConfigError(f"{where} must contain non-empty strings")
        if item.strip() in names:
            raise ToolLoadingConfigError(f"{where} lists '{item.strip()}' twice")
        names.append(item.strip())
    return names


def _optional_text(raw: Mapping[str, Any], key: str, where: str) -> Optional[str]:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ToolLoadingConfigError(f"{where}.{key} must be a non-empty string")
    return value.strip()


def _required_text(raw: Mapping[str, Any], key: str, where: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolLoadingConfigError(f"{where}.{key} must be a non-empty string")
    return value.strip()


def _check_schema(schema: Any, where: str) -> Dict[str, Any]:
    if not isinstance(schema, Mapping):
        raise ToolLoadingConfigError(f"{where} must be a JSON Schema object")
    schema = json.loads(json.dumps(schema))
    if schema.get("type", "object") != "object":
        raise ToolLoadingConfigError(f"{where} must describe an object (type: object)")
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ToolLoadingConfigError(f"{where} is not a valid JSON Schema: {exc.message}") from None
    return schema


def _parse_tools(raw: Any) -> Dict[str, ToolSpec]:
    if not isinstance(raw, Mapping) or not raw:
        raise ToolLoadingConfigError("tool_loading.tools must map each tool name to its schema")
    tools: Dict[str, ToolSpec] = {}
    for name, entry in raw.items():
        where = f"tool_loading.tools.{name}"
        if not isinstance(name, str) or not name.strip():
            raise ToolLoadingConfigError("tool_loading.tools keys must be non-empty tool names")
        if not isinstance(entry, Mapping):
            raise ToolLoadingConfigError(f"{where} must be a mapping")
        _reject_unknown_keys(entry, _TOOL_KEYS, where)
        simulated = entry.get("simulated_output")
        if simulated is not None and not isinstance(simulated, str):
            simulated = json.dumps(simulated, ensure_ascii=False)
        answers = _parse_answers(entry.get("answers"), f"{where}.answers")
        if answers and entry.get("action") is not None:
            raise ToolLoadingConfigError(f"{where}: answers and action cannot both be set")
        action = entry.get("action")
        if action is not None and (not isinstance(action, str) or not action.strip()):
            raise ToolLoadingConfigError(f"{where}.action must be a non-empty string")
        tools[name.strip()] = ToolSpec(
            name=name.strip(),
            description=_required_text(entry, "description", where),
            parameters=_check_schema(entry.get("parameters", {"type": "object", "properties": {}}), f"{where}.parameters"),
            simulated_output=simulated,
            action=action.strip().lower() if isinstance(action, str) else None,
            answers=answers,
        )
    return tools


def _parse_answers(raw: Any, where: str) -> Tuple[ToolAnswer, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not raw:
        raise ToolLoadingConfigError(f"{where} must be a non-empty list of answers")
    answers: List[ToolAnswer] = []
    for index, entry in enumerate(raw):
        at = f"{where}[{index}]"
        if not isinstance(entry, Mapping):
            raise ToolLoadingConfigError(f"{at} must be a mapping")
        _reject_unknown_keys(entry, _ANSWER_KEYS, at)
        arguments = entry.get("arguments", {})
        if not isinstance(arguments, Mapping):
            raise ToolLoadingConfigError(f"{at}.arguments must map argument names to values")
        if "output" not in entry or entry["output"] is None:
            raise ToolLoadingConfigError(f"{at}.output is required")
        output = entry["output"]
        if not isinstance(output, str):
            output = json.dumps(output, ensure_ascii=False)
        loads = tuple(_string_list(entry["loads"], f"{at}.loads")) if entry.get("loads") is not None else ()
        answers.append(ToolAnswer(arguments=json.loads(json.dumps(arguments)), output=output, loads=loads))
    return tuple(answers)


def _parse_loader(raw: Any) -> LoaderSpec:
    if not isinstance(raw, Mapping):
        raise ToolLoadingConfigError("tool_loading.loader must be a mapping with at least a name")
    _reject_unknown_keys(raw, _LOADER_KEYS, "tool_loading.loader")
    group_argument = raw.get("group_argument", "group")
    if not isinstance(group_argument, str) or not group_argument.strip():
        raise ToolLoadingConfigError("tool_loading.loader.group_argument must be a non-empty string")
    allow_multiple = raw.get("allow_multiple", False)
    if not isinstance(allow_multiple, bool):
        raise ToolLoadingConfigError("tool_loading.loader.allow_multiple must be true or false")
    extra = raw.get("extra_parameters") or {}
    if not isinstance(extra, Mapping):
        raise ToolLoadingConfigError("tool_loading.loader.extra_parameters must map argument names to JSON Schemas")
    if group_argument.strip() in extra:
        raise ToolLoadingConfigError("tool_loading.loader.extra_parameters must not redefine the group argument")
    for key, schema in extra.items():
        if not isinstance(schema, Mapping):
            raise ToolLoadingConfigError(f"tool_loading.loader.extra_parameters.{key} must be a JSON Schema object")
    loader = LoaderSpec(
        name=_required_text(raw, "name", "tool_loading.loader"),
        group_argument=group_argument.strip(),
        description=str(raw.get("description") or "Load a tool group. Its tools can be called from your next turn.").strip(),
        group_description=_optional_text(raw, "group_description", "tool_loading.loader"),
        allow_multiple=allow_multiple,
        extra_parameters=json.loads(json.dumps(dict(extra))),
    )
    _check_schema(loader.parameters_schema(), "tool_loading.loader (derived parameters)")
    return loader


def _parse_groups(raw: Any) -> Dict[str, ToolGroup]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ToolLoadingConfigError("tool_loading.groups must map each group name to its description and tools")
    groups: Dict[str, ToolGroup] = {}
    for name, entry in raw.items():
        where = f"tool_loading.groups.{name}"
        if not isinstance(name, str) or not name.strip():
            raise ToolLoadingConfigError("tool_loading.groups keys must be non-empty group names")
        if not isinstance(entry, Mapping):
            raise ToolLoadingConfigError(f"{where} must be a mapping")
        _reject_unknown_keys(entry, _GROUP_KEYS, where)
        description = _required_text(entry, "description", where)
        if "\n" in description:
            raise ToolLoadingConfigError(f"{where}.description must be one line")
        tools = _string_list(entry.get("tools"), f"{where}.tools")
        if not tools:
            raise ToolLoadingConfigError(f"{where}.tools must name at least one tool")
        groups[name.strip()] = ToolGroup(name=name.strip(), description=description, tools=tuple(tools))
    return groups


def _parse_best_path(raw: Any) -> Optional[int]:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ToolLoadingConfigError("tool_loading.best_path must be a mapping")
    _reject_unknown_keys(raw, _BEST_PATH_KEYS, "tool_loading.best_path")
    calls = raw.get("tool_calls")
    if isinstance(calls, bool) or not isinstance(calls, int) or calls < 0:
        raise ToolLoadingConfigError(
            "tool_loading.best_path.tool_calls must be a whole number of tool calls (0 or more), loads included"
        )
    return calls


def _parse_presentation(raw: Any) -> Presentation:
    if raw is None:
        return Presentation()
    if not isinstance(raw, Mapping):
        raise ToolLoadingConfigError("tool_loading.presentation must be a mapping")
    _reject_unknown_keys(raw, _PRESENTATION_KEYS, "tool_loading.presentation")
    defaults = Presentation()
    delivery = str(raw.get("delivery", defaults.delivery))
    if delivery not in DELIVERIES:
        raise ToolLoadingConfigError(
            "tool_loading.presentation.delivery must be 'tool_result', 'message' or 'tool_list'"
        )
    schema_style = str(raw.get("schema_style", defaults.schema_style))
    if schema_style not in _SCHEMA_STYLES:
        raise ToolLoadingConfigError(f"tool_loading.presentation.schema_style must be one of {sorted(_SCHEMA_STYLES)}")
    json_layout = str(raw.get("json_layout", defaults.json_layout))
    if json_layout not in _JSON_LAYOUTS:
        raise ToolLoadingConfigError(f"tool_loading.presentation.json_layout must be one of {sorted(_JSON_LAYOUTS)}")
    templates: Dict[str, str] = {}
    for key in (
        "catalogue_template",
        "group_line_template",
        "loaded_template",
        "loaded_ack_template",
        "loaded_message_template",
        "loader_description_template",
    ):
        value = raw.get(key, getattr(defaults, key))
        if not isinstance(value, str) or not value.strip():
            raise ToolLoadingConfigError(f"tool_loading.presentation.{key} must be a non-empty string")
        templates[key] = value
    messages = dict(DEFAULT_MESSAGES)
    overrides = raw.get("messages") or {}
    if not isinstance(overrides, Mapping):
        raise ToolLoadingConfigError("tool_loading.presentation.messages must be a mapping")
    for key, value in overrides.items():
        if key not in DEFAULT_MESSAGES:
            raise ToolLoadingConfigError(
                f"tool_loading.presentation.messages.{key} is not a recognised message "
                f"(allowed: {', '.join(sorted(DEFAULT_MESSAGES))})"
            )
        if not isinstance(value, str) or not value.strip():
            raise ToolLoadingConfigError(f"tool_loading.presentation.messages.{key} must be a non-empty string")
        messages[key] = value
        allowed = {"loader_name", "groups_csv", *_MESSAGE_PLACEHOLDERS[key]}
        unknown = sorted(name for name in _placeholders(value) if name not in allowed)
        if unknown:
            # Only a warning: such a text has always loaded, and is shown as written.
            warnings.warn(
                f"tool_loading.presentation.messages.{key} shows {{{unknown[0]}}} to the model as it is written: "
                f"it is not a placeholder of this message (they are: {', '.join(sorted(allowed))})",
                stacklevel=2,
            )
    answers = _text_mapping(raw, "tool_list_answers", DEFAULT_TOOL_LIST_ANSWERS)
    problem_codes = _text_mapping(raw, "problem_codes", PROBLEM_CODES)
    problem_template = raw.get("problem_template", defaults.problem_template)
    if not isinstance(problem_template, str) or not problem_template.strip():
        raise ToolLoadingConfigError("tool_loading.presentation.problem_template must be a non-empty string")
    problem_separator = raw.get("problem_separator", defaults.problem_separator)
    if not isinstance(problem_separator, str):
        raise ToolLoadingConfigError("tool_loading.presentation.problem_separator must be a string")
    problem_limit = raw.get("problem_limit", defaults.problem_limit)
    if isinstance(problem_limit, bool) or not isinstance(problem_limit, int) or problem_limit < 1:
        raise ToolLoadingConfigError("tool_loading.presentation.problem_limit must be a whole number, 1 or more")
    _reject_unseen_texts([*raw, *(f"messages.{key}" for key in overrides)], delivery, answers)
    return Presentation(
        delivery=delivery,
        schema_style=schema_style,
        json_layout=json_layout,
        messages=messages,
        tool_list_answers=answers,
        problem_template=problem_template,
        problem_separator=problem_separator,
        problem_codes=problem_codes,
        problem_limit=problem_limit,
        **templates,
    )


def _text_mapping(raw: Mapping[str, Any], key: str, allowed: Iterable[str]) -> Dict[str, str]:
    where = f"tool_loading.presentation.{key}"
    value = raw.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ToolLoadingConfigError(f"{where} must be a mapping")
    _reject_unknown_keys(value, allowed, where)
    for name, text in value.items():
        if not isinstance(text, str) or not text.strip():
            raise ToolLoadingConfigError(f"{where}.{name} must be a non-empty string")
    return dict(value)


def _reject_unseen_texts(keys: Iterable[str], delivery: str, answers: Mapping[str, str]) -> None:
    """Reject a custom text the model would never see, saying what would show it."""
    for key in keys:
        where = f"tool_loading.presentation.{key}"
        if delivery not in _SHOWN_IN.get(key, DELIVERIES):
            raise ToolLoadingConfigError(
                f"{where} is never shown to the model with delivery '{delivery}' "
                f"(it belongs to {' and '.join(_SHOWN_IN[key])}); remove it"
            )
        if delivery != DELIVERY_TOOL_LIST or key not in _CARRIED_BY:
            continue
        placeholder, carriers = _CARRIED_BY[key]
        used = set()
        for answer in carriers:
            used |= _placeholders(answers.get(answer, DEFAULT_TOOL_LIST_ANSWERS[answer]))
        if not used & {placeholder, placeholder + "_json"}:
            names = " or ".join(f"tool_list_answers.{answer}" for answer in carriers)
            raise ToolLoadingConfigError(
                f"{where} is never shown to the model: no template uses it. "
                f"Put {{{placeholder}}} or {{{placeholder}_json}} in {names}, or remove it"
            )


# Stands in for run-time text (an error message, a made-up tool name).
_AWKWARD_TEXT = 'a "quoted" \\ value\non two lines'


def _check_tool_list_templates(config: ToolLoadingConfig) -> None:
    """Render the custom tool_list answers with samples, so a bad template fails here and not mid-run."""
    presentation = config.presentation
    where = "tool_loading.presentation."
    _check_placeholders(where + "problem_template", presentation.problem_template, _with_json({"path": "", "code": ""}))
    custom_problems = (presentation.problem_template, presentation.problem_separator) != (
        DEFAULT_PROBLEM_TEMPLATE, DEFAULT_PROBLEM_SEPARATOR
    )
    for answer, default in DEFAULT_TOOL_LIST_ANSWERS.items():
        custom = answer in presentation.tool_list_answers
        if not custom and not (answer == ANSWER_INVALID_ARGUMENTS and custom_problems):
            continue  # built in: valid for any value
        template = presentation.tool_list_answers.get(answer, default)
        for sample in _answer_samples(config, answer, no_problems=custom):
            awkward = config.answer_values(answer, **sample)
            _check_placeholders(f"{where}tool_list_answers.{answer}", template, awkward)
            # The same answer with harmless run-time text. A template that is
            # JSON then has to be JSON with every other value too.
            easy_sample = {**sample, "message": "x", "problems": [{"path": "/x", "code": "type"}]}
            if answer == ANSWER_UNKNOWN_TOOL:
                easy_sample["tool"] = "x"
            easy = config.answer_values(answer, **easy_sample)
            plain = {key: value if key.endswith("_json") or key == "problems" else "x" for key, value in easy.items()}
            harmless = [_render(template, plain), _render(template, easy)]
            if custom and _LOOKS_LIKE_JSON.match(template) and not any(_starts_with_json(text) for text in harmless):
                raise ToolLoadingConfigError(
                    f"{where}tool_list_answers.{answer} looks like JSON but never is. Check its braces and commas, "
                    "and use the _json form of placeholders, for example {message_json}"
                )
            meant_as_json = not custom or any(_is_json(text) for text in harmless)
            rendered = _render(template, awkward)
            if meant_as_json and rendered.strip() and not _is_json(rendered):
                raise ToolLoadingConfigError(
                    f"{where}tool_list_answers.{answer} is JSON, but stops being JSON for some values (text with a "
                    "quote, a backslash or a line break; several or no problems). Use the _json form of its "
                    "placeholders without quotes around them, for example {message_json} (and {path_json} in "
                    "problem_template), and write [{problems}]"
                )


def _answer_samples(config: ToolLoadingConfig, answer: str, *, no_problems: bool) -> List[Dict[str, Any]]:
    """Details for one answer with every configured value and awkward run-time text."""
    names = config.all_tool_names()
    base: Dict[str, Any] = {
        "callable_tools": names,
        # Every configured name at once: a character that breaks JSON in one shows up.
        "tool": _AWKWARD_TEXT if answer == ANSWER_UNKNOWN_TOOL else " ".join(names),
        "message": _AWKWARD_TEXT,
    }
    if answer in (ANSWER_LOADED, ANSWER_ALREADY_LOADED):
        return [{**base, "group": group} for group in config.groups]
    if answer == ANSWER_NOT_LOADED:
        return [{**base, "group": group, "loaded_this_turn": flag} for group in config.groups for flag in (False, True)]
    if answer == ANSWER_INVALID_ARGUMENTS:
        samples = [{**base, "problems": [{"path": f"/{_AWKWARD_TEXT}", "code": code}] * 2} for code in PROBLEM_CODES]
        return samples + ([{**base, "problems": []}] if no_problems else [])
    return [base]


def _check_placeholders(where: str, template: str, values: Mapping[str, str]) -> None:
    for near in _NEAR_PLACEHOLDER.finditer(template):
        if re.sub(r"\W", "_", near.group(1).strip()) in values:
            raise ToolLoadingConfigError(
                f"{where} has {near.group(0)}, which is not filled in: write placeholders without spaces or dashes, "
                "for example {message_json}"
            )
    unknown = sorted(_placeholders(template) - set(values))
    if unknown:
        raise ToolLoadingConfigError(
            f"{where} uses unknown placeholder {{{unknown[0]}}} (allowed: {', '.join(sorted(values))}; "
            f"write {{{{{unknown[0]}}}}} for the literal text {{{unknown[0]}}})"
        )


# An object, or a list that holds quotes, objects, lists or one bare placeholder.
_LOOKS_LIKE_JSON = re.compile(r"""\s*(?:\{\s*"|\[\s*(?:"|\[|\{\s*"|\{\w+\}\s*\]\s*$))""")
# { message } or {message-json}: meant as a placeholder, but not one.
_NEAR_PLACEHOLDER = re.compile(r"\{(\s+\w+\s*|\w+\s+|\s*\w+(?:-\w+)+\s*)\}")


def _starts_with_json(text: str) -> bool:
    try:
        json.JSONDecoder().raw_decode(text.strip())
    except ValueError:
        return False
    return True


def _is_json(text: str) -> bool:
    """Whether the text is a JSON object or list, or several (such as one per line).

    A quoted sentence is JSON too, strictly speaking, but it is meant as text.
    """
    rest = text.strip()
    found = False
    while rest:
        try:
            value, end = json.JSONDecoder().raw_decode(rest)
        except ValueError:
            return False
        if not isinstance(value, (dict, list)):
            return False
        found = True
        rest = rest[end:].lstrip()
    return found


# ---------------------------------------------------------------------------
# Rendering / validation helpers
# ---------------------------------------------------------------------------


def _fill(template: str, values: Mapping[str, str], run_time: Mapping[str, str] = {}) -> str:
    """Replace ``{key}`` for known keys only, leaving every other brace alone.

    Values from the config may hold placeholders of their own (a loader
    description with ``{groups_csv}``), and those are filled too, each by the
    values after it. ``run_time`` values, which the model may have written, go
    in last and together: braces inside a made-up tool name are never filled.
    """
    result = template
    for key, value in values.items():
        result = result.replace("{" + key + "}", str(value))
    return re.sub(r"\{(\w+)\}", lambda match: str(run_time.get(match.group(1), match.group(0))), result)


# {name} is a placeholder; {{name}} is the literal text {name}.
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}|\{([^\W\d]\w*)\}")


def _placeholders(template: str) -> set:
    return {match.group(2) for match in _PLACEHOLDER.finditer(template) if match.group(2)}


def _render(template: str, values: Mapping[str, str]) -> str:
    """Fill a checked template in one pass, so braces inside a value are never filled again."""
    return _PLACEHOLDER.sub(lambda match: values[match.group(2)] if match.group(2) else "{" + match.group(1) + "}", template)


def _with_json(texts: Mapping[str, str]) -> Dict[str, str]:
    """Each text as is, and under ``<name>_json`` as a JSON string (quotes included)."""
    return {**texts, **{key + "_json": _compact(value) for key, value in texts.items()}}


def _compact(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def tool_message_content(record: ExecutedToolCall) -> str:
    """What a tool-role message shows for one executed call (tool_list delivery)."""
    if record.model_content is not None:
        return record.model_content
    if record.status == "ok":
        return record.output if record.output is not None else ""
    return _render(DEFAULT_TOOL_LIST_ANSWERS[ANSWER_TOOL_ERROR], _with_json({"message": record.error or record.status}))


def _tool_payload(spec: ToolSpec, style: str) -> Dict[str, Any]:
    body = {"name": spec.name, "description": spec.description, "parameters": dict(spec.parameters)}
    if style == "openai":
        return {"type": "function", "function": body}
    return body


def _schema_problems(schema: Mapping[str, Any], args: Mapping[str, Any]) -> Optional[str]:
    validator = Draft202012Validator(dict(schema))
    errors = sorted(validator.iter_errors(dict(args)), key=lambda error: list(error.absolute_path))
    if not errors:
        return None
    parts = []
    for error in errors[:5]:
        location = "/".join(str(part) for part in error.absolute_path)
        parts.append(f"{location}: {error.message}" if location else error.message)
    if len(errors) > 5:
        parts.append(f"and {len(errors) - 5} more")
    return "; ".join(parts)


# Checked on a value in this fixed order (not the schema's key order).
_SCALAR_KEYWORDS = (
    "enum", "const", "minLength", "maxLength", "pattern",
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
)
_ARRAY_KEYWORDS = ("minItems", "maxItems")
# One entry at the value's path when no option matches (anyOf) or not
# exactly one does (oneOf); the options' own problems are not reported.
_COMBINATOR_KEYWORDS = ("anyOf", "oneOf")
PROBLEM_CODES = ("type", "required", "additionalProperties", *_SCALAR_KEYWORDS, *_ARRAY_KEYWORDS, *_COMBINATOR_KEYWORDS)


def _problem_list(schema: Mapping[str, Any], args: Mapping[str, Any]) -> List[Dict[str, str]]:
    """Schema problems as ``{"path", "code"}`` entries for an ``invalid_arguments`` answer.

    ``path`` is a JSON pointer: ``""`` for the arguments object itself, and
    ``required`` names the missing property (``/edits/0/replace``).
    ``additionalProperties`` is reported once, on the object that has extra
    keys. Within an object the order is: missing required properties, then
    extra keys, then each present property in schema order. A value of the
    wrong type reports only ``type``. Other keywords on one value follow a
    fixed order (``_SCALAR_KEYWORDS``, then array sizes), and an ``anyOf``
    or ``oneOf`` that fails adds one entry at the value after its other
    problems. Duplicates are dropped. Every problem is returned:
    ``presentation.problem_limit`` caps only what the model is shown, never
    how a call is scored. Empty when no problem can be named.
    """
    found: List[Tuple[str, str]] = []
    _walk_problems(schema, args, "", found)
    problems: List[Dict[str, str]] = []
    seen = set()
    for path, code in found:
        if (path, code) in seen:
            continue
        seen.add((path, code))
        problems.append({"path": path, "code": code})
    return problems


def _walk_problems(schema: Any, value: Any, path: str, found: List[Tuple[str, str]]) -> None:
    if not isinstance(schema, Mapping):
        return
    declared = schema.get("type")
    if declared is not None:
        types = declared if isinstance(declared, list) else [declared]
        if not any(_json_type_matches(value, kind) for kind in types):
            found.append((path, "type"))
            return
    if isinstance(value, Mapping):
        properties = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
        for name in schema.get("required") or []:
            if name not in value:
                found.append((f"{path}/{_pointer_part(name)}", "required"))
        if schema.get("additionalProperties") is False and any(key not in properties for key in value):
            found.append((path, "additionalProperties"))
        for name, child in properties.items():
            if name in value:
                _walk_problems(child, value[name], f"{path}/{_pointer_part(name)}", found)
    elif isinstance(value, list):
        for key in _ARRAY_KEYWORDS:
            if key in schema and not Draft202012Validator({key: schema[key]}).is_valid(value):
                found.append((path, key))
        items = schema.get("items")
        if isinstance(items, Mapping):
            for index, item in enumerate(value):
                _walk_problems(items, item, f"{path}/{index}", found)
    else:
        for key in _SCALAR_KEYWORDS:
            if key in schema and not Draft202012Validator({key: schema[key]}).is_valid(value):
                found.append((path, key))
    for key in _COMBINATOR_KEYWORDS:
        options = schema.get(key)
        if not isinstance(options, list):
            continue
        matches = sum(1 for option in options if Draft202012Validator(option).is_valid(value))
        if (key == "anyOf" and matches == 0) or (key == "oneOf" and matches != 1):
            found.append((path, key))


def _json_type_matches(value: Any, kind: str) -> bool:
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "null":
        return value is None
    if kind == "object":
        return isinstance(value, Mapping)
    if kind == "array":
        return isinstance(value, list)
    return True


def _pointer_part(name: Any) -> str:
    return str(name).replace("~", "~0").replace("/", "~1")


def event_counts(summary: Optional[Mapping[str, Any]]) -> Dict[str, int]:
    """Counts per :data:`COUNT_KEYS` entry from a result summary (zeros when absent).

    Event kinds come from ``counts``; ``missing_load`` and
    ``excess_tool_calls`` from ``efficiency`` when the scenario states
    ``expected_groups`` or ``best_path``.
    """
    counts = {key: 0 for key in COUNT_KEYS}
    if not isinstance(summary, Mapping):
        return counts
    if isinstance(summary.get("counts"), Mapping):
        for kind, value in summary["counts"].items():
            if kind in counts:
                counts[kind] = int(value or 0)
    efficiency = summary.get("efficiency")
    if isinstance(efficiency, Mapping):
        counts[COUNT_MISSING_LOAD] = len(efficiency.get("missing_loads") or [])
        counts[COUNT_EXCESS_TOOL_CALLS] = int(efficiency.get("excess_tool_calls") or 0)
    return counts
