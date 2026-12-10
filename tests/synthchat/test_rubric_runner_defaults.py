from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from SynthChat.services.rubric_runner import RubricRunner
from shared.llm.config import DEFAULT_MODEL, DEFAULT_OPENAI_MODEL


def _patch_runner_deps(monkeypatch, settings_data, captured):
    monkeypatch.setattr("shared.utilities.env.load_env_file", lambda: False)
    monkeypatch.setattr("SynthChat.utils.yaml_loader.load_config", lambda name: settings_data)

    def fake_create_client(*, config):
        captured["config"] = config
        return SimpleNamespace(provider_name=config.provider, model_name=config.model)

    class FakeEngine:
        def __init__(self, *, llm_client, rubrics_dir, config_path, logger):
            self.llm_client = llm_client
            self.rubric_repo = SimpleNamespace()

    monkeypatch.setattr("SynthChat.services.rubric_runner.create_client", fake_create_client)
    monkeypatch.setattr("SynthChat.services.rubric_runner.ImprovementEngine", FakeEngine)


@pytest.mark.parametrize("improvement", [{}, {"model": None}, {"model": ""}, {"model": "   "}])
def test_rubric_runner_openrouter_defaults_to_shared_default_model(monkeypatch, tmp_path: Path, improvement):
    captured = {}
    _patch_runner_deps(monkeypatch, {"llm": {"improvement": improvement}}, captured)

    RubricRunner(rubrics_dir=tmp_path, backend="openrouter")

    assert captured["config"].provider == "openrouter"
    assert captured["config"].model == DEFAULT_MODEL


@pytest.mark.parametrize("improvement", [{}, {"model": None}, {"model": ""}, {"model": "   "}])
def test_rubric_runner_openai_responses_defaults_to_shared_openai_model(monkeypatch, tmp_path: Path, improvement):
    captured = {}
    _patch_runner_deps(monkeypatch, {"llm": {"improvement": improvement}}, captured)

    RubricRunner(rubrics_dir=tmp_path, backend="openai_responses")

    assert captured["config"].provider == "openai_responses"
    assert captured["config"].model == DEFAULT_OPENAI_MODEL


def test_rubric_runner_openai_responses_uses_configured_model(monkeypatch, tmp_path: Path):
    captured = {}
    _patch_runner_deps(
        monkeypatch,
        {"llm": {"improvement": {"model": " gpt-6-sol "}}},
        captured,
    )

    RubricRunner(rubrics_dir=tmp_path, backend="openai_responses")

    assert captured["config"].provider == "openai_responses"
    assert captured["config"].model == "gpt-6-sol"
