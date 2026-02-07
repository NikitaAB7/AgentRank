from __future__ import annotations

import json
from pathlib import Path

import yaml

from evaluation.reputation_dynamics import ReputationState, update_two_sided_reputation


def load_yaml(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    base = Path(__file__).resolve().parents[1]
    exp_cfg = load_yaml(base / "config" / "experiments.yaml")["experiments"]["two_sided_reputation"]

    rep_state = ReputationState(aggregator="ema", feedback_type="granular")
    eval_scores = {
        "effective_quality": 0.9,
        "relevance": 0.8,
    }
    update_two_sided_reputation(
        rep_state,
        responder_id="agent_1",
        questioner_id="agent_2",
        eval_scores=eval_scores,
        alpha=exp_cfg["ema_alpha"],
    )

    output_path = base / "data" / "results" / "two_sided_reputation.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rep_state.rep_scores, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
