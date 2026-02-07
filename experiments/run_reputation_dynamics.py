from __future__ import annotations

import json
from pathlib import Path

import yaml

from evaluation.reputation_dynamics import ReputationState


def load_yaml(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    base = Path(__file__).resolve().parents[1]
    exp_cfg = load_yaml(base / "config" / "experiments.yaml")["experiments"]["reputation_dynamics"]

    results = {}
    for schedule in exp_cfg["schedules"]:
        for agg in exp_cfg["aggregators"]:
            for feedback in exp_cfg["feedback_types"]:
                state = ReputationState(aggregator=agg, feedback_type=feedback)
                for step in range(20):
                    state.update("agent_1", score=0.8 if schedule != "switch" else (0.2 if step > 10 else 0.8))
                results[f"{schedule}:{agg}:{feedback}"] = state.rep_scores.get("agent_1", 0.0)

    output_path = base / "data" / "results" / "reputation_dynamics.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
