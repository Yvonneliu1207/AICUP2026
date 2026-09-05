from __future__ import annotations

import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .agents import AGENT_REGISTRY, Agent
from .contracts import RunContext, StageResult
from .utils import canonical_json, ensure_dir, sha256_text, write_json


class PipelineOrchestrator:
    """Small dependency-aware orchestrator with cache, retry, and lineage logs."""

    def __init__(self, project_root: str | Path, config: dict[str, Any]) -> None:
        self.project_root = Path(project_root).resolve()
        self.config = config
        run_cfg = config.get("run", {})
        output_root = Path(str(run_cfg.get("output_dir", self.project_root / "runs")))
        if not output_root.is_absolute():
            output_root = self.project_root / output_root
        run_id = str(run_cfg.get("run_id") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
        self.run_dir = ensure_dir(output_root / run_id)
        self.context = RunContext(
            project_root=self.project_root,
            run_dir=self.run_dir,
            run_id=run_id,
            config=config,
        )
        self.events_path = self.run_dir / "events.jsonl"
        self.cache_enabled = bool(run_cfg.get("cache", True))
        self.max_retries = int(run_cfg.get("max_retries", 1))

    def _event(self, event: str, stage: str | None = None, **payload: Any) -> None:
        row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": self.context.run_id,
            "event": event,
            "stage": stage,
            **payload,
        }
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _expand_with_dependencies(self, selected: Iterable[str] | None) -> set[str]:
        if selected is None:
            return set(AGENT_REGISTRY)
        required = set(selected)
        unknown = required - set(AGENT_REGISTRY)
        if unknown:
            raise KeyError(f"Unknown stages: {sorted(unknown)}")
        changed = True
        while changed:
            changed = False
            for name in list(required):
                for dependency in AGENT_REGISTRY[name].dependencies:
                    if dependency not in required:
                        required.add(dependency)
                        changed = True
        return required

    def _topological_order(self, selected: Iterable[str] | None = None) -> list[str]:
        required = self._expand_with_dependencies(selected)
        order: list[str] = []
        temporary: set[str] = set()
        permanent: set[str] = set()

        def visit(name: str) -> None:
            if name in permanent or name not in required:
                return
            if name in temporary:
                raise RuntimeError(f"Cycle detected at stage: {name}")
            temporary.add(name)
            for dependency in AGENT_REGISTRY[name].dependencies:
                visit(dependency)
            temporary.remove(name)
            permanent.add(name)
            order.append(name)

        for stage_name in AGENT_REGISTRY:
            visit(stage_name)
        return order

    def _dependency_signature(self, agent: Agent) -> list[dict[str, Any]]:
        signature: list[dict[str, Any]] = []
        for dependency in agent.dependencies:
            result = self.context.state[dependency]
            artifacts = []
            for artifact in result.artifacts.values():
                path = Path(artifact.path)
                stat_payload: dict[str, Any] = {"path": artifact.path, "exists": path.exists()}
                if path.exists():
                    stat = path.stat()
                    stat_payload.update({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
                artifacts.append(stat_payload)
            signature.append({"stage": dependency, "metrics": result.metrics, "artifacts": artifacts})
        return signature

    def _fingerprint(self, agent: Agent) -> str:
        payload = {
            "stage": agent.name,
            "config": self.config,
            "dependencies": self._dependency_signature(agent),
            "pipeline_version": "1.3.0",
        }
        return sha256_text(canonical_json(payload))

    @staticmethod
    def _result_artifacts_exist(result: StageResult) -> bool:
        return all(artifact.exists() for artifact in result.artifacts.values())

    def _try_load_cache(self, agent: Agent, fingerprint: str) -> StageResult | None:
        status_path = self.context.stage_dir(agent.name) / ".stage_status.json"
        if not self.cache_enabled or not status_path.exists():
            return None
        try:
            payload = json.loads(status_path.read_text(encoding="utf-8"))
            if payload.get("fingerprint") != fingerprint or payload.get("status") != "succeeded":
                return None
            result = StageResult.from_dict(payload["result"])
            if not self._result_artifacts_exist(result):
                return None
            return result
        except Exception:
            return None

    def _save_status(
        self,
        agent: Agent,
        fingerprint: str,
        status: str,
        result: StageResult | None = None,
        error: str | None = None,
        duration_seconds: float | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "stage": agent.name,
            "status": status,
            "fingerprint": fingerprint,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": duration_seconds,
        }
        if result is not None:
            payload["result"] = result.to_dict()
        if error is not None:
            payload["error"] = error
        write_json(self.context.stage_dir(agent.name) / ".stage_status.json", payload)

    def run(self, selected: Iterable[str] | None = None) -> dict[str, StageResult]:
        order = self._topological_order(selected)
        self._event("run_started", stages=order)
        started = time.perf_counter()
        failed_stage: str | None = None

        try:
            for stage_name in order:
                agent = AGENT_REGISTRY[stage_name]()
                fingerprint = self._fingerprint(agent)
                cached = self._try_load_cache(agent, fingerprint)
                if cached is not None:
                    self.context.state[stage_name] = cached
                    self._event("stage_cache_hit", stage=stage_name, metrics=cached.metrics)
                    print(f"[cache] {stage_name}: {cached.metrics}")
                    continue

                self._event("stage_started", stage=stage_name, dependencies=list(agent.dependencies))
                attempt = 0
                while True:
                    attempt += 1
                    stage_started = time.perf_counter()
                    try:
                        result = agent.run(self.context)
                        duration = time.perf_counter() - stage_started
                        self.context.state[stage_name] = result
                        self._save_status(
                            agent,
                            fingerprint,
                            status="succeeded",
                            result=result,
                            duration_seconds=round(duration, 6),
                        )
                        self._event(
                            "stage_succeeded",
                            stage=stage_name,
                            attempt=attempt,
                            duration_seconds=round(duration, 6),
                            metrics=result.metrics,
                        )
                        print(f"[ok]    {stage_name}: {result.metrics}")
                        break
                    except Exception as exc:
                        duration = time.perf_counter() - stage_started
                        retryable = attempt <= self.max_retries
                        self._event(
                            "stage_failed",
                            stage=stage_name,
                            attempt=attempt,
                            retryable=retryable,
                            duration_seconds=round(duration, 6),
                            error=f"{type(exc).__name__}: {exc}",
                        )
                        if retryable:
                            print(f"[retry] {stage_name}: {type(exc).__name__}: {exc}")
                            continue
                        failed_stage = stage_name
                        error_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
                        self._save_status(
                            agent,
                            fingerprint,
                            status="failed",
                            error=error_text,
                            duration_seconds=round(duration, 6),
                        )
                        raise
        finally:
            duration = time.perf_counter() - started
            summary = {
                "run_id": self.context.run_id,
                "run_dir": str(self.run_dir),
                "status": "failed" if failed_stage else "succeeded",
                "failed_stage": failed_stage,
                "duration_seconds": round(duration, 6),
                "stages": {name: result.to_dict() for name, result in self.context.state.items()},
            }
            write_json(self.run_dir / "run_summary.json", summary)
            self._event(
                "run_finished",
                status=summary["status"],
                failed_stage=failed_stage,
                duration_seconds=summary["duration_seconds"],
            )
        return self.context.state
