from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass(slots=True)
class Artifact:
    """A file or directory emitted by one pipeline stage."""

    name: str
    path: str
    media_type: str = "application/octet-stream"
    metadata: dict[str, Any] = field(default_factory=dict)

    def exists(self) -> bool:
        return Path(self.path).exists()


@dataclass(slots=True)
class StageResult:
    """Stable output contract shared by all agents."""

    artifacts: dict[str, Artifact] = field(default_factory=dict)
    metrics: dict[str, float | int | str | bool] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifacts": {name: asdict(item) for name, item in self.artifacts.items()},
            "metrics": self.metrics,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StageResult":
        artifacts = {
            name: Artifact(**artifact_payload)
            for name, artifact_payload in payload.get("artifacts", {}).items()
        }
        return cls(
            artifacts=artifacts,
            metrics=dict(payload.get("metrics", {})),
            notes=list(payload.get("notes", [])),
        )


@dataclass
class RunContext:
    """Mutable run context passed to every agent."""

    project_root: Path
    run_dir: Path
    run_id: str
    config: dict[str, Any]
    state: dict[str, StageResult] = field(default_factory=dict)

    def stage_dir(self, stage_name: str) -> Path:
        path = self.run_dir / stage_name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def require_artifact(self, stage_name: str, artifact_name: str) -> Path:
        try:
            artifact = self.state[stage_name].artifacts[artifact_name]
        except KeyError as exc:
            raise KeyError(
                f"Missing artifact '{artifact_name}' from stage '{stage_name}'."
            ) from exc
        path = Path(artifact.path)
        if not path.exists():
            raise FileNotFoundError(path)
        return path
