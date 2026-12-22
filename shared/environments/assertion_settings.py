"""Whether an assertion can settle if an answer is right, read from its settings alone.

Running an assertion is lenient: a forgotten key, a misspelled tool name or a
time that YAML read as a number makes it pass for every answer, or for none.
These two functions find that before anything runs. They start nothing, so
they cost no environment and no model call.
"""

from __future__ import annotations

import re
from datetime import date
from difflib import get_close_matches
from typing import Any, Dict, Mapping, Optional, Tuple

from .final_text import VALUE_KINDS
from .tool_loading import ToolLoadingConfig, _schema_problems
from .validator import same_form

# What each assertion needs, and what it may have besides.
ASSERTION_KEYS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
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
_CALL_STATUSES = ("ok", "error", "blocked")
# Keywords that let a call take arguments beyond the listed properties.
_OPEN_SCHEMA = {"anyOf", "oneOf", "allOf", "if", "$ref", "dependentSchemas", "patternProperties"}
_ONLY_A_VARIABLE = re.compile(r"\{\w+\}")


def assertion_problem(assertion: Any, *, filled: bool = True) -> Optional[str]:
    """What is wrong with an assertion's keys and values (``None``: nothing).

    Pass ``filled=False`` for an assertion as its author wrote it, before its
    template variables are filled. Its texts must then be real texts, since
    YAML reads an unquoted ``12:30`` as 750 and ``yes`` as true. A value that
    is only a variable, such as ``{task_total}``, is left for later.
    """
    if not isinstance(assertion, Mapping):
        return "the assertion must be a mapping, such as {type: path_exists, path: notes.md}"
    atype = assertion.get("type")
    if atype == "final_text_flags":
        return "final_text_flags only marks things for a person and never fails, so it can't check an answer"
    if not isinstance(atype, str) or atype not in ASSERTION_KEYS:
        return f"unknown assertion type: {atype}"
    needed, optional = ASSERTION_KEYS[atype]
    missing = [key for key in needed if key not in assertion]
    unknown = sorted(str(key) for key in set(assertion) - {"type", *needed, *optional})
    if missing or unknown:
        parts = [missing and f"needs {', '.join(missing)}", unknown and f"doesn't read {', '.join(unknown)}"]
        return f"{atype} " + " and ".join(part for part in parts if part)
    for key in (*needed, *optional):
        value = assertion.get(key)
        if key not in assertion or (not filled and isinstance(value, str) and _ONLY_A_VARIABLE.fullmatch(value.strip())):
            continue
        problem = _value_problem(atype, key, value, filled)
        if problem:
            return f"{atype}: {key} {problem}"
    if atype == "tool_arguments_match" and not {"fields", "equal_except"} & set(assertion):
        return f"{atype} needs fields and/or equal_except"
    if atype == "final_text_grounded" and set(assertion.get("kinds") or VALUE_KINDS) == {"quote"}:
        return f"{atype}: a quote is only marked for a person and never fails, so kinds needs another kind too"
    return None


def _value_problem(atype: str, key: str, value: Any, filled: bool) -> Optional[str]:
    if key == "line":
        whole = isinstance(value, int) and not isinstance(value, bool) and value >= 1
        return None if whole else "must be a whole number, 1 or more"
    if key == "arithmetic":
        return None if isinstance(value, bool) else "must be true or false"
    if key == "arguments":
        return None if isinstance(value, Mapping) else "must be a mapping"
    if key == "value" and atype == "frontmatter_field_equals":
        return "is empty" if value is None else None
    if key == "equal_except":
        if not isinstance(value, Mapping) or set(value) - {"fields", "ignore"} or "fields" not in value:
            return "takes fields and ignore, nothing else"
        if not isinstance(value["fields"], list) or len(value["fields"]) < 2:
            return "needs two or more fields"
        ignored = _pattern_problem(value["ignore"], filled) if "ignore" in value else None
        return _texts_problem(value["fields"], filled) or (ignored and f"ignore {ignored}")
    if key == "fields" and atype == "tool_arguments_match":
        if not isinstance(value, Mapping) or not value:
            return "must map argument names to patterns"
        return next((f"'{name}' {problem}" for name, item in value.items() if (problem := _pattern_problem(item, filled))), None)
    if key in {"texts", "fields", "allowed", "kinds"}:
        problem = _texts_problem(value, filled)
        unknown = [] if problem or key != "kinds" else [kind for kind in value if kind not in VALUE_KINDS]
        return problem or (f"has '{unknown[0]}'; it takes {', '.join(VALUE_KINDS)}" if unknown else None)
    if key == "pattern":
        return _pattern_problem(value, filled)
    problem = _text_problem(value, filled)
    if key == "path" and not problem and ".." in re.split(r"[\\/]", str(value)):
        return "must stay inside the environment, without '..'"
    if key == "status" and not problem and value not in _CALL_STATUSES:
        return f"must be one of: {', '.join(_CALL_STATUSES)}"
    return problem


def _text_problem(value: Any, filled: bool) -> Optional[str]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return "must be a non-empty text"
    # A variable may hold a number or a date, which is compared as text.
    if isinstance(value, str) or (filled and isinstance(value, (int, float, date)) and not isinstance(value, bool)):
        return None
    return f"must be a text: put it in quotes (YAML read {value!r}; an unquoted 12:30 becomes 750 and yes becomes true)"


def _texts_problem(value: Any, filled: bool) -> Optional[str]:
    if not isinstance(value, list) or not value:
        return "must be a list of texts, not an empty one"
    return next((f"has a bad entry: it {problem}" for item in value if (problem := _text_problem(item, filled))), None)


def _pattern_problem(value: Any, filled: bool) -> Optional[str]:
    problem = _text_problem(value, filled)
    if problem is None:
        try:
            re.compile(str(value))
        except re.error as exc:
            return f"is a bad pattern: {exc}"
    return problem


def assertion_name_problem(
    assertion: Mapping[str, Any], environment_config: Optional[Mapping[str, Any]], tool_schema: Optional[Mapping[str, Any]]
) -> Optional[str]:
    """Whether a filled assertion names a tool, group or argument that its environment doesn't have.

    The tools are those of ``tool_loading``, else ``allowed_tools`` and the
    environment's tool schema, under the full names that calls are recorded with.
    """
    loading = ToolLoadingConfig.from_environment_config(environment_config)
    if "group" in assertion:
        if loading is None:
            return "group_loaded requires a tool_loading block in the environment"
        return _unlisted("tool group", str(assertion["group"]), loading.groups, "")
    if "tool" not in assertion:
        return None
    name = str(assertion["tool"])
    if loading is None:
        allowed = (environment_config or {}).get("allowed_tools")
        names = {str(item) for item in allowed} if isinstance(allowed, list) else set()
        for agent, tools in ((tool_schema or {}).get("tools") or {}).items():
            names |= {f"{agent}_{tool['name']}" for tool in tools or [] if isinstance(tool, Mapping) and tool.get("name")}
        problem = _unlisted("tool", name, names, "in the environment's tool schema or allowed_tools")
        return problem and f"{problem} If calls do use this name, list it in environment.allowed_tools; that blocks every tool not listed"
    if assertion["type"] == "tool_not_called" and not get_close_matches(name, loading.all_tool_names(), n=1, cutoff=0.9):
        return None  # A tool that doesn't exist can still be tried. Only a near miss is taken for a misspelling.
    problem = _unlisted("tool", name, loading.all_tool_names(), "in tool_loading")
    if problem or assertion.get("status", "ok") != "ok" or not assertion.get("arguments"):
        return problem
    # A call with arguments that the tool doesn't take is refused, so it never ends ``ok``.
    # The check may name only some of them, so rules about the whole call don't apply here.
    schema, arguments = loading.argument_schemas()[name], same_form(assertion["arguments"])
    listed = schema.get("properties") or {}
    if (listed or schema.get("additionalProperties") is False) and not schema.get("additionalProperties") and not _OPEN_SCHEMA & set(schema):
        problem = next((found for key in arguments if (found := _unlisted("argument", key, listed, f"in tool '{name}'"))), None)
    each = {key: schema[key] for key in ("properties", "$defs", "definitions") if key in schema}
    given = {key: value for key, value in arguments.items() if value is not None}  # null: the call leaves it out
    wrong = problem or _schema_problems(each, given)
    return f"no call to '{name}' can end ok with these arguments: {wrong}" if wrong else None


def _unlisted(kind: str, name: str, known: Any, where: str) -> Optional[str]:
    if name in known:
        return None
    names = sorted(str(item) for item in known)
    close = [item for item in names if item.endswith(f"_{name}")][:3] or get_close_matches(name, names, n=1)
    meant = "; did you mean " + " or ".join(f"'{item}'" for item in close) + "?" if close else "."
    return f"there is no {kind} '{name}'" + (f" {where}" if where else "") + meant

