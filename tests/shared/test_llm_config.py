from __future__ import annotations

from pathlib import Path

import yaml

from shared.llm import DEFAULT_MODEL as EXPORTED_DEFAULT_MODEL
from shared.llm.config import DEFAULT_MODEL, LLMConfig


def test_default_model_constant_and_from_env_fallback(monkeypatch):
    monkeypatch.setattr("shared.llm.config._load_env_file", lambda: False)
    monkeypatch.delenv("IMPROVEMENT_BACKEND", raising=False)
    monkeypatch.delenv("IMPROVEMENT_MODEL", raising=False)

    assert DEFAULT_MODEL == "anthropic/claude-haiku-5.5"
    assert EXPORTED_DEFAULT_MODEL == DEFAULT_MODEL

    config = LLMConfig.from_env()
    assert config.provider == "openrouter"
    assert config.model == DEFAULT_MODEL


def test_judge_rubric_yaml_and_env_example_match_default_model():
    repo_root = Path(__file__).resolve().parents[2]
    judge_yaml = yaml.safe_load(
        (repo_root / "Trainers/grpo/configs/rewards/judge_rubric.yaml").read_text(encoding="utf-8")
    )
    assert judge_yaml["judge"]["model"] == DEFAULT_MODEL

    env_lines = (repo_root / ".env.example").read_text(encoding="utf-8").splitlines()
    assert f"OPENROUTER_MODEL={DEFAULT_MODEL}" in env_lines


def test_openrouter_provider_routing_preserves_privacy_controls(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    routing = {
        "order": ["Example Provider"],
        "allow_fallbacks": False,
        "require_parameters": True,
        "data_collection": "deny",
        "zdr": True,
        "only": ["Example Provider"],
        "ignore": ["Fallback Provider"],
    }

    config = LLMConfig.from_env(
        config_defaults={
            "provider": "openrouter",
            "model": "example/model",
            "provider_routing": routing,
        }
    )

    assert config.provider_routing == routing
    assert config.provider_routing is not routing


def test_openrouter_provider_routing_requires_mapping(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    try:
        LLMConfig.from_env(
            config_defaults={
                "provider_routing": ["zdr"],
            }
        )
    except ValueError as error:
        assert str(error) == "provider_routing must be a mapping"
    else:
        raise AssertionError("Expected provider_routing mapping validation")
