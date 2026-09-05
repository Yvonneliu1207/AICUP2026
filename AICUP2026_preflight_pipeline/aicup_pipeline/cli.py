from __future__ import annotations

import argparse
from pathlib import Path

from .agents import AGENT_REGISTRY
from .orchestrator import PipelineOrchestrator
from .utils import load_yaml


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI CUP 2026 preflight pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Execute the dependency-aware pipeline")
    run_parser.add_argument("--config", required=True, help="YAML configuration file")
    run_parser.add_argument(
        "--stages",
        nargs="*",
        choices=list(AGENT_REGISTRY),
        help="Optional subset; dependencies are included automatically",
    )

    plan_parser = subparsers.add_parser("plan", help="Print the ordered stage plan")
    plan_parser.add_argument("--config", required=True, help="YAML configuration file")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config_path = Path(args.config).resolve()
    config = load_yaml(config_path)
    project_root = config_path.parent.parent if config_path.parent.name == "configs" else config_path.parent
    orchestrator = PipelineOrchestrator(project_root=project_root, config=config)

    if args.command == "plan":
        for index, stage in enumerate(orchestrator._topological_order(), start=1):
            dependencies = ", ".join(AGENT_REGISTRY[stage].dependencies) or "-"
            print(f"{index:02d}. {stage}  <-  {dependencies}")
        return

    orchestrator.run(selected=args.stages or None)
    print(f"Run directory: {orchestrator.run_dir}")


if __name__ == "__main__":
    main()
