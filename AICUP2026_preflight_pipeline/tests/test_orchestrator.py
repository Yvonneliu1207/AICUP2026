from pathlib import Path

from aicup_pipeline.orchestrator import PipelineOrchestrator


def test_dependency_plan(tmp_path: Path) -> None:
    config = {"run": {"output_dir": str(tmp_path), "run_id": "test"}}
    orchestrator = PipelineOrchestrator(project_root=tmp_path, config=config)
    order = orchestrator._topological_order(["10_package_submission"])
    assert order[-1] == "10_package_submission"
    assert "00_bootstrap_data" in order
    assert "09_evaluate" in order
