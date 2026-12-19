"""Codex ACP sessions must not offer models routed to other providers."""

import pytest

from acp_adapter.model_catalog import build_model_state


@pytest.mark.parametrize("current_model", ["codex-listed", "codex-unlisted"])
def test_codex_picker_only_lists_codex_models(monkeypatch, current_model):
    codex_models = ["codex-listed", "codex-alternative"]
    monkeypatch.setattr(
        "hermes_cli.inventory.build_models_payload",
        lambda *_args, **_kwargs: {
            "providers": [
                {"slug": "openai-codex", "models": codex_models},
                {"slug": "openai", "models": ["codex-listed"]},
                {"slug": "anthropic", "models": ["other-model"]},
            ],
        },
    )
    monkeypatch.setattr(
        "acp_adapter.model_catalog._named_custom_provider_catalogs",
        lambda: [("custom:local", "Local", [("local-model", "")])],
    )

    state = build_model_state(current_model, "openai-codex", "")

    assert state is not None
    assert state.current_model_id == f"openai-codex:{current_model}"
    assert {item.model_id for item in state.available_models} == {
        f"openai-codex:{model}" for model in [*codex_models, current_model]
    }
