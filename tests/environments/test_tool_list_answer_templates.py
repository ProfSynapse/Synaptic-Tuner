"""An application's own ``tool_list`` answers: layout, words and language.

The application here is a Spanish-language library desk. Its tool names,
loader and answers share nothing with the built-in format, and scoring, proofs
and training rows must come out the same as with the built-in answers.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "environments"))

from test_tool_loading_default_answers import play  # noqa: E402

from shared.environments import EnvironmentValidator  # noqa: E402
from shared.environments.external_executor import ExternalToolReply  # noqa: E402
from shared.environments.proof import prove  # noqa: E402
from shared.environments.tool_loading import DEFAULT_MESSAGES, ToolLoadingConfig, ToolLoadingConfigError  # noqa: E402
from SynthChat.generator import ScenarioLoader  # noqa: E402

LIBRARY_ANSWERS = {
    "delivery": "tool_list",
    "tool_list_answers": {
        "loaded": "<listo cajon='{group}'>{tool_names_csv}</listo>",
        "already_loaded": "<ya-abierto cajon='{group}'/>",
        "not_loaded": "<cerrado>{instruction}</cerrado>",
        "unknown_tool": "<desconocida>{tool}. Puede usar: {callable_tools}</desconocida>",
        "invalid_arguments": "<revisar herramienta='{tool}'>\n{problems}\n{message}\n</revisar>",
        "tool_error": "<fallo>{message}</fallo>",
    },
    "problem_template": "* {path}: {code}",
    "problem_separator": "\n",
    "problem_codes": {"required": "falta", "enum": "no existe", "type": "tipo incorrecto"},
    "problem_limit": 2,
    "messages": {
        "tool_list_not_loaded": "Abra primero el cajón con {loader_name} {loader_args}.",
        "tool_list_loaded_this_turn": "El cajón se acaba de abrir. Repita en el paso siguiente.",
        "wrong_arguments": "Datos no válidos para {tool}.",
        "unknown_group": "No hay ningún cajón {group}.",
    },
}
BUILT_IN_WORDS = (
    "outcome", "completed", "alreadyLoaded", "unavailable", "tool_not_loaded", "unknown_tool", "validation_failed",
    "invalid_arguments", "problems", "failed", "tool_error", "instruction", "from your next step", "required",
)


def _object(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


def _library(presentation):
    loan = {"socio": {"type": "string"}, "libro": {"type": "string"}, "dias": {"type": "integer"}}
    return {
        "loop": {"mode": "agentic"},
        "tool_loading": {
            "loader": {"name": "abrir_cajon", "group_argument": "cajon", "description": "Abre un cajón de herramientas."},
            "starting_tools": ["buscar_libro"],
            "groups": {"prestamos": {"description": "Prestar libros.", "tools": ["prestar_libro", "leer_ficha"]}},
            "tools": {
                "buscar_libro": {"description": "Busca un libro.", "parameters": _object({"titulo": {"type": "string"}}), "simulated_output": "estante 4"},
                "prestar_libro": {"description": "Presta un libro.", "parameters": _object(loan, loan)},
                "leer_ficha": {"description": "Lee una ficha.", "parameters": _object({"ficha": {"type": "string"}}), "action": "read"},
            },
            "expected_groups": ["prestamos"],
            "best_path": {"tool_calls": 2},
            "presentation": presentation,
        },
        "assertions": [{"id": "prestado", "type": "tool_called", "tool": "prestar_libro", "arguments": {"socio": "ana"}}],
    }


class LibraryRules:
    def handles(self, tool):
        return tool == "prestar_libro"

    def run(self, *, tool, arguments, **_):
        if arguments["dias"] > 30:
            return ExternalToolReply(status="error", error='El máximo es "30" días {tool}.', classification="wrong_arguments")
        if arguments["socio"] == "luis":
            return ExternalToolReply(status="error", error="Luis debe un libro.")
        return ExternalToolReply(status="ok", output="Prestado.")


def _loan(**changes):
    return ("prestar_libro", {"socio": "ana", "libro": "Rayuela", "dias": 7, **changes})


OPEN = ("abrir_cajon", {"cajon": "prestamos"})
SCRIPT = [
    [("devolver_libro", {})],
    [_loan()],
    [("abrir_cajon", {"cajon": "multas"})],
    [OPEN, _loan()],
    [OPEN],
    [("prestar_libro", {})],
    [_loan(dias=90)],
    [_loan(socio="luis")],
    [("leer_ficha", {"ficha": "x"})],
    [_loan()],
    "Hecho.",
]


def _tool_texts(played):
    return [message["content"] for message in played["messages"] if message["role"] == "tool"]


def test_an_application_can_choose_every_word_and_the_whole_layout():
    played = play(_library(LIBRARY_ANSWERS), SCRIPT, LibraryRules())
    texts = _tool_texts(played)
    runtime_error = played["result"]["executed_tools"][-2]["error"]
    assert texts == [
        "<desconocida>devolver_libro. Puede usar: abrir_cajon, buscar_libro</desconocida>",
        '<cerrado>Abra primero el cajón con abrir_cajon {"cajon":"prestamos"}.</cerrado>',
        "<revisar herramienta='abrir_cajon'>\n* /cajon: no existe\nNo hay ningún cajón multas.\n</revisar>",
        "<listo cajon='prestamos'>prestar_libro, leer_ficha</listo>",
        "<cerrado>El cajón se acaba de abrir. Repita en el paso siguiente.</cerrado>",
        "<ya-abierto cajon='prestamos'/>",
        # Three problems, two shown.
        "<revisar herramienta='prestar_libro'>\n* /socio: falta\n* /libro: falta\nDatos no válidos para prestar_libro.\n</revisar>",
        # The checker's own message, its braces and quotes untouched.
        "<revisar herramienta='prestar_libro'>\n\nEl máximo es \"30\" días {tool}.\n</revisar>",
        "<fallo>Luis debe un libro.</fallo>",
        # A runtime action that failed after the gate uses the same layout.
        f"<fallo>{runtime_error}</fallo>",
        "Prestado.",
    ]
    assert not [word for word in BUILT_IN_WORDS for text in texts if word in text.replace(runtime_error, "")]


def _structure(played):
    """What scoring, projection and judges read, without the texts the model saw."""
    result = played["result"]
    return {
        "passed": result["passed"],
        "counts": played["counts"],
        "efficiency": result["tool_loading"]["efficiency"],
        "events": [(event["kind"], event["turn_index"], event["tool"]) for event in result["tool_loading"]["events"]],
        "calls": [(call["name"], call["status"], call["recoverable"]) for call in result["executed_tools"]],
        "codes": [issue.get("code") for issue in result["issues"]],
        "follows": [entry.get("follows_detail") for entry in played["trace"] if entry["kind"] == "assistant_response"],
        "rows": [row["metadata"]["turn_index"] for row in played["rows"]],
    }


def test_a_custom_layout_scores_and_projects_like_the_built_in_one():
    custom = _structure(play(_library(LIBRARY_ANSWERS), SCRIPT, LibraryRules()))
    assert custom == _structure(play(_library({"delivery": "tool_list"}), SCRIPT, LibraryRules()))
    counts = {kind: count for kind, count in custom["counts"].items() if count}
    assert counts == {
        "load": 1, "needless_load": 1, "call_before_load": 2, "wrong_arguments": 2,
        "unknown_group": 1, "unknown_tool": 1, "excess_tool_calls": 9,
    }
    assert custom["passed"] is True and custom["rows"]


def test_history_and_proofs_hold_with_a_custom_layout():
    environment = _library(LIBRARY_ANSWERS)
    history = [
        {"user": "Abra préstamos."},
        {"tool_calls": [{"name": "abrir_cajon", "arguments": {"cajon": "prestamos"}}]},
        {"assistant": "Abierto."},
    ]
    played = play({**environment, "history": history}, [[_loan()], "Hecho."], LibraryRules())
    assert _tool_texts(played) == ["<listo cajon='prestamos'>prestar_libro, leer_ficha</listo>", "Prestado."]
    assert played["result"]["passed"] and [row["metadata"]["turn_index"] for row in played["rows"]] == [1, 2]

    opened = {"tool_calls": [{"name": OPEN[0], "arguments": OPEN[1]}]}
    can = {"world": "can", "solution": [opened, {"tool_calls": [{"name": "prestar_libro", "arguments": _loan()[1]}]}]}
    refused = {"tool_calls": [{"name": "prestar_libro", "arguments": _loan(dias=90)[1]}]}
    cannot = {"world": "cannot", "solution": [opened, refused], "fails_at": {"assertions": ["prestado"], "step": 2}}
    validator = EnvironmentValidator(backend="local", external_executor=LibraryRules())
    for proof in (can, cannot):
        result = prove(validator, {**environment, "proof": proof})
        assert result.holds, result.reason


def test_a_custom_json_layout_stays_valid_json_for_any_value():
    presentation = {
        "delivery": "tool_list",
        "tool_list_answers": {
            "loaded": '{"ok":true,"cajon":"{group}","herramientas":{tool_names_json}}',
            "invalid_arguments": '{"ok":false,"motivo":{message_json},"campos":[{problems}]}',
            "unknown_tool": '{"ok":false,"motivo":{message_json},"hay":{callable_tools_json}}',
        },
        "problem_template": '{"campo":{path_json}}',
        "messages": {"unknown_tool": "No existe {tool}."},
    }
    texts = _tool_texts(play(_library(presentation), [[('raro "x"', {})], [OPEN], [("prestar_libro", {})], [_loan(dias=90)], "."], LibraryRules()))
    assert json.loads(texts[0]) == {"ok": False, "motivo": 'No existe raro "x".', "hay": ["abrir_cajon", "buscar_libro"]}
    assert json.loads(texts[1]) == {"ok": True, "cajon": "prestamos", "herramientas": ["prestar_libro", "leer_ficha"]}
    assert json.loads(texts[2])["campos"] == [{"campo": "/socio"}, {"campo": "/libro"}, {"campo": "/dias"}]
    assert json.loads(texts[3]) == {"ok": False, "motivo": 'El máximo es "30" días {tool}.', "campos": []}


def test_one_replaced_answer_leaves_the_others_built_in():
    presentation = {"delivery": "tool_list", "tool_list_answers": {"unknown_tool": "No hay {{tool}} {tool}"}}
    texts = _tool_texts(play(_library(presentation), [[("x", {})], [("abrir_cajon", {})], [OPEN], [_loan(dias=90)], "."], LibraryRules()))
    assert texts[0] == "No hay {tool} x"
    assert texts[1] == '{"outcome":"validation_failed","error":"invalid_arguments","problems":[{"path":"/cajon","code":"required"}]}'
    # The built-in layout does not carry an external checker's message.
    assert texts[3] == '{"outcome":"validation_failed","error":"invalid_arguments"}'


def test_the_problem_limit_never_changes_the_score():
    environment = _library({"delivery": "tool_list", "problem_limit": 1})
    environment["tool_loading"]["loader"]["extra_parameters"] = {"nota": {"type": "string"}}
    played = play(environment, [[("abrir_cajon", {"cajon": "multas", "nota": 3})], "."])
    assert json.loads(_tool_texts(played)[0])["problems"] == [{"path": "/cajon", "code": "enum"}]
    assert played["counts"]["wrong_arguments"] == 1 and played["counts"]["unknown_group"] == 0


ANSWERS = "tool_list_answers"


@pytest.mark.parametrize(
    "presentation,error",
    [
        # Malformed settings.
        ({ANSWERS: {"loadd": "x"}}, r"tool_list_answers\.loadd is not a recognised key"),
        ({ANSWERS: ["x"]}, r"tool_list_answers must be a mapping"),
        ({ANSWERS: {"loaded": " "}}, r"tool_list_answers\.loaded must be a non-empty string"),
        ({ANSWERS: {"loaded": {"ok": True}}}, r"tool_list_answers\.loaded must be a non-empty string"),
        ({ANSWERS: {"loaded": "{gruop} ready"}}, r"answers\.loaded uses unknown placeholder \{gruop\} \(allowed: .*group"),
        ({ANSWERS: {"loaded": "{message}"}}, r"unknown placeholder \{message\}"),
        ({"problem_template": "{field}"}, r"problem_template uses unknown placeholder \{field\}"),
        ({"problem_template": 3}, r"problem_template must be a non-empty string"),
        ({"problem_separator": 3}, r"problem_separator must be a string"),
        ({"problem_codes": {"missing": "x"}}, r"problem_codes\.missing is not a recognised key"),
        ({"problem_limit": 0}, r"problem_limit must be a whole number, 1 or more"),
        ({"problem_limit": True}, r"problem_limit must be a whole number, 1 or more"),
        # JSON that a quote in a value would break.
        ({ANSWERS: {"tool_error": '{"error":"{message}"}'}}, r"answers\.tool_error is JSON, but stops being JSON"),
        ({"problem_template": '{"at":"{path}"}'}, r"answers\.invalid_arguments is JSON, but stops being JSON"),
        ({"problem_template": "{path}"}, r"answers\.invalid_arguments is JSON, but stops being JSON"),
        ({ANSWERS: {"invalid_arguments": '{"at":{problems}}'}}, r"answers\.invalid_arguments is JSON, but stops being JSON"),
        ({"problem_separator": ";"}, r"answers\.invalid_arguments is JSON, but stops being JSON"),
        ({ANSWERS: {"invalid_arguments": '{"at":[{problems}]}'}, "problem_separator": ";"}, r"stops being JSON"),
        ({ANSWERS: {"invalid_arguments": '{"at":["{code}"]}'}}, r"unknown placeholder \{code\}"),
        (
            {"problem_template": '{"c":"{code}"}', "problem_codes": {"oneOf": 'not "one"'}},
            r"answers\.invalid_arguments is JSON, but stops being JSON",
        ),
        (
            {ANSWERS: {"not_loaded": '{"do":"{instruction}"}'}, "messages": {"tool_list_not_loaded": "Load {group}.",
             "tool_list_loaded_this_turn": 'Loaded "just now".'}},
            r"answers\.not_loaded is JSON, but stops being JSON",
        ),
        # Meant as JSON, but never is.
        ({ANSWERS: {"tool_error": '{"ok":false,"why":{message}}'}}, r"answers\.tool_error looks like JSON but never is"),
        ({ANSWERS: {"tool_error": '{"ok":false,"why":{message_json}'}}, r"looks like JSON but never is"),
        ({ANSWERS: {"loaded": "[{tool_names_csv}]"}}, r"answers\.loaded looks like JSON but never is"),
        ({ANSWERS: {"invalid_arguments": '{"errors":{{problems}}}'}}, r"looks like JSON but never is"),
        ({ANSWERS: {"tool_error": "{ message }"}}, r"has \{ message \}, which is not filled in"),
        ({ANSWERS: {"tool_error": "{message-json}"}}, r"has \{message-json\}, which is not filled in"),
        # Texts the model would never see.
        ({"messages": {"unknown_tool": "x"}}, r"messages\.unknown_tool is never shown .*\{message\}.*answers\.unknown_tool"),
        ({"messages": {"wrong_arguments": "x"}}, r"messages\.wrong_arguments is never shown"),
        ({"messages": {"call_before_load": "x"}}, r"messages\.call_before_load is never shown"),
        ({"messages": {"tool_list_not_loaded": "x"}, ANSWERS: {"not_loaded": "closed"}}, r"tool_list_not_loaded is never shown"),
        ({"messages": {"tool_list_next": "x"}, ANSWERS: {"loaded": "a", "already_loaded": "b"}}, r"tool_list_next is never shown"),
        ({"problem_limit": 3, ANSWERS: {"invalid_arguments": "{message}"}}, r"problem_limit is never shown"),
        ({"loaded_template": "x"}, r"loaded_template is never shown to the model with delivery 'tool_list' \(it belongs to tool_result\)"),
        ({"delivery": "tool_result", ANSWERS: {"loaded": "x"}}, r"tool_list_answers is never shown .* 'tool_result'"),
        ({"delivery": "message", "messages": {"tool_list_next": "x"}}, r"messages\.tool_list_next is never shown"),
        ({"delivery": "tool_result", "loaded_message_template": "x"}, r"loaded_message_template is never shown"),
    ],
)
def test_bad_or_unseen_texts_fail_when_the_config_loads(presentation, error):
    block = _library({"delivery": "tool_list", **presentation})["tool_loading"]
    with pytest.raises(ToolLoadingConfigError, match=error):
        ToolLoadingConfig.from_mapping(block)


@pytest.mark.parametrize(
    "presentation",
    [
        {ANSWERS: {"invalid_arguments": "{problems}"}, "problem_separator": "\n"},  # one object per line
        {ANSWERS: {"tool_error": '"{message}"'}},
        {ANSWERS: {"tool_error": "[{tool}] {message}"}},
        {ANSWERS: {"tool_error": '{"ok":false}\nReason: {message}'}},
        {ANSWERS: {"loaded": "[{tool_names_json}]", "already_loaded": "{tool_names_json}"}},
        {ANSWERS: {"unknown_tool": "Use {{ or }} freely, and {3}"}},
    ],
)
def test_ordinary_layouts_that_only_resemble_broken_json_load(presentation):
    ToolLoadingConfig.from_mapping(_library({"delivery": "tool_list", **presentation})["tool_loading"])


def test_a_misspelt_placeholder_in_a_message_warns_and_still_loads():
    block = _library({"delivery": "tool_list", "messages": {"tool_list_not_loaded": "Load {gruop} first."}})["tool_loading"]
    with pytest.warns(UserWarning, match=r"messages\.tool_list_not_loaded shows \{gruop\} to the model as it is written"):
        config = ToolLoadingConfig.from_mapping(block)
    assert "Load {gruop} first." in config.tool_list_answer("not_loaded", tool="t", group="prestamos")


def test_every_default_message_uses_only_its_own_placeholders(recwarn):
    ToolLoadingConfig.from_mapping(
        _library({"delivery": "tool_result", "messages": {k: v for k, v in DEFAULT_MESSAGES.items() if not k.startswith("tool_list")}})["tool_loading"]
    )
    presentation = {"delivery": "tool_list", "messages": {k: v for k, v in DEFAULT_MESSAGES.items() if k.startswith("tool_list")}}
    ToolLoadingConfig.from_mapping(_library(presentation)["tool_loading"])
    assert not recwarn.list


def test_placeholders_in_the_apps_own_config_text_are_filled():
    block = _library({"delivery": "tool_list"})["tool_loading"]
    block["loader"]["description"] = "Load a group.\n{groups}\nor {groups_csv}"
    block["presentation"]["loader_description_template"] = "{intro}"
    # {groups} belongs to this template; {groups_csv} never did.
    description = ToolLoadingConfig.from_mapping(block).tool_list_loader().description
    assert description == "Load a group.\n- prestamos: Prestar libros.\nor {groups_csv}"

    block["presentation"] = {"delivery": "tool_result", "loaded_template": "{description}\n{tools}"}
    block["loader"]["description"] = "Load one of: {groups_csv}"
    block["groups"]["prestamos"]["description"] = "Loans, with {tool_names_csv}. Not {group}."
    config = ToolLoadingConfig.from_mapping(block)
    assert "Load one of: prestamos" in config.render_catalogue()
    loaded = config.render_loaded("prestamos", config.presentation.loaded_template)
    # Each value is filled by the ones after it, as it always was.
    assert loaded.startswith("Loans, with prestar_libro, leer_ficha. Not {group}.")
    assert "- prestamos: Loans, with {tool_names_csv}. Not {group}." in config.render_catalogue()


def test_a_made_up_tool_name_is_never_filled_in():
    presentation = {
        "delivery": "tool_list",
        ANSWERS: {"unknown_tool": "{message}"},
        "messages": {"unknown_tool": "No {tool}. Use {callable_tools}."},
    }
    texts = _tool_texts(play(_library(presentation), [[("{callable_tools}", {})], "."], LibraryRules()))
    assert texts == ["No {callable_tools}. Use abrir_cajon, buscar_libro."]


def test_a_config_value_that_breaks_a_json_layout_fails_when_the_config_loads():
    block = copy.deepcopy(_library({"delivery": "tool_list", ANSWERS: {"loaded": '{"about":"{description}"}'}})["tool_loading"])
    ToolLoadingConfig.from_mapping(block)
    block["groups"]["prestamos"]["description"] = 'Prestar "libros".'
    with pytest.raises(ToolLoadingConfigError, match=r"answers\.loaded is JSON, but stops being JSON"):
        ToolLoadingConfig.from_mapping(block)


def test_the_example_scenario_with_its_own_answers_loads():
    scenario = ScenarioLoader(ROOT / "SynthChat" / "scenarios").get_scenario("tool_loading_garden_watering_own_answers")
    config = ToolLoadingConfig.from_environment_config(scenario["environment"])
    assert config.tool_list_answer("tool_error", message="No water.") == "Not done: No water."
    assert config.tool_list_answer(
        "invalid_arguments", message="m", problems=[{"path": "/time", "code": "pattern"}, {"path": "/bed", "code": "required"}]
    ) == "Not done. Check these:\n- /time: wrong format\n- /bed: missing\nm"
