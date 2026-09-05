#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Print per-class quality-gate acceptance diagnostics.")
    parser.add_argument(
        "run_dir",
        nargs="?",
        default="runs/local_qwen_preflight",
        help="Pipeline run directory (default: runs/local_qwen_preflight)",
    )
    args = parser.parse_args()

    report_path = Path(args.run_dir) / "03_quality_gate" / "quality_report.json"
    if not report_path.is_file():
        raise SystemExit(f"quality report not found: {report_path}")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    stats = report.get("class_stats", {})
    if not stats:
        rates = report.get("class_acceptance_rate", {})
        print("Legacy quality report (rates only):")
        for name, rate in sorted(rates.items()):
            print(f"{name:<20} acceptance_rate={rate:.1%}")
        return

    print(
        f"{'Class':<20}{'Evaluated':>10}{'Accepted':>10}{'TrainAcc':>10}{'EvalAcc':>9}{'Rejected':>10}"
        f"{'Rate':>10}{'Quota':>8}{'Met':>7}"
    )
    print("-" * 104)
    for name, item in sorted(stats.items()):
        print(
            f"{name:<20}{item['evaluated']:>10}{item['accepted']:>10}"
            f"{item.get('accepted_train', 0):>10}{item.get('accepted_eval', 0):>9}{item['rejected']:>10}"
            f"{item['acceptance_rate']:>9.1%}{item.get('quota', 0):>8}"
            f"{str(item.get('quota_met', True)):>7}"
        )
        reasons = item.get("rejection_reasons", {})
        predictions = item.get("rejected_vlm_predictions", {})
        if reasons:
            print("  rejection reasons:", ", ".join(f"{k}={v}" for k, v in reasons.items()))
        if predictions:
            print("  rejected predictions:", ", ".join(f"{k}={v}" for k, v in predictions.items()))
    print("-" * 104)
    subtype_stats = report.get("generator_subtype_stats", {})
    if subtype_stats:
        print("\nGenerator subtype diagnostics")
        for defect_type, subtypes in sorted(subtype_stats.items()):
            print(f"  {defect_type}:")
            for subtype, item in sorted(subtypes.items()):
                preds = ", ".join(f"{k}={v}" for k, v in item.get("predictions", {}).items())
                print(
                    f"    {subtype:<18} evaluated={item.get('evaluated',0):>3} "
                    f"accepted={item.get('accepted',0):>3} rate={item.get('acceptance_rate',0):>6.1%}"
                    + (f" predictions: {preds}" if preds else "")
                )

    robustness = report.get("robustness_condition_stats", {})
    if robustness:
        print("\nRobustness condition diagnostics")
        print(f"{'Condition':<28}{'Evaluated':>10}{'Accepted':>10}{'Rejected':>10}{'Rate':>10}")
        print("-" * 68)
        for name, item in sorted(robustness.items()):
            print(f"{name:<28}{item.get('evaluated',0):>10}{item.get('accepted',0):>10}{item.get('rejected',0):>10}{item.get('acceptance_rate',0):>9.1%}")
        print()

    matrix = report.get("vlm_confusion_matrix", {})
    if matrix:
        labels = sorted({k for k in matrix} | {p for row in matrix.values() for p in row})
        print("\nVLM confusion matrix (rows=expected, cols=predicted)")
        print(f"{'expected':<20}" + "".join(f"{x[:9]:>10}" for x in labels))
        print("-" * (20 + 10 * len(labels)))
        for expected in sorted(matrix):
            print(f"{expected:<20}" + "".join(f"{matrix[expected].get(x, 0):>10}" for x in labels))
        print()

    print(
        f"initial={report.get('initial_total', report.get('total'))}  "
        f"regenerated={report.get('regenerated_total', 0)}  "
        f"evaluated={report.get('total_evaluated', report.get('total'))}  "
        f"accepted={report.get('accepted')}  rejected={report.get('rejected')}  "
        f"quota_satisfied={report.get('quota_satisfied', 'n/a')}"
    )


if __name__ == "__main__":
    main()
