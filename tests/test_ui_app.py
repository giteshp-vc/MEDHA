from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import ui_app
from ui_app import providers_for_selection


def test_groq_gemini_selection_uses_expected_stage_providers():
    assert providers_for_selection("groq_gemini") == ("groq", "gemini")
    assert providers_for_selection("groq") == ("groq",)


def test_run_project_task_uses_orchestrator_with_ephemeral_sources(monkeypatch):
    planner_client = object()
    execution_client = object()
    monkeypatch.setattr(
        ui_app,
        "create_pipeline_clients",
        Mock(return_value=(planner_client, execution_client)),
    )
    orchestrator = Mock()
    orchestrator.run_task = AsyncMock(
        return_value=SimpleNamespace(model_dump=lambda mode: {"execution_id": "exec-test"})
    )
    orchestrator_factory = Mock(return_value=orchestrator)
    monkeypatch.setattr(ui_app, "MedhaOrchestrator", orchestrator_factory)

    class Upload:
        name = "../project-notes.md"

        @staticmethod
        def getvalue():
            return b"project notes"

    result = ui_app.run_project_task(
        task="Summarize the project notes",
        provider="groq_gemini",
        mode="balanced",
        concurrency=2,
        uploads=[Upload()],
        source_urls=["https://example.com/brief"],
    )

    assert result == {"execution_id": "exec-test"}
    orchestrator_factory.assert_called_once_with(
        llm_client=execution_client,
        planner_client=planner_client,
        max_concurrency=2,
        storage_mode="ephemeral",
        execution_mode="balanced",
    )
    run_kwargs = orchestrator.run_task.await_args.kwargs
    assert run_kwargs["user_input"] == "Summarize the project notes"
    assert run_kwargs["storage_mode"] == "ephemeral"
    assert run_kwargs["source_urls"] == ["https://example.com/brief"]
    assert Path(run_kwargs["documents"][0]).name == "0_project-notes.md"
    assert run_kwargs["allowed_document_root"] not in (None, "")
