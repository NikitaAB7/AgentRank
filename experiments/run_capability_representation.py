from __future__ import annotations

import json
from pathlib import Path

import yaml

from environment.nanda_kb import MedicalKnowledgeBase, generate_nanda_tasks
from environment.registry import CapabilityRegistry
from environment.sandbox import create_agent_population


def load_yaml(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    base = Path(__file__).resolve().parents[1]
    agents_cfg = load_yaml(base / "config" / "agents.yaml")["agents"]
    tasks_cfg = load_yaml(base / "config" / "tasks.yaml")["tasks"]
    exp_cfg = load_yaml(base / "config" / "experiments.yaml")["experiments"]["capability_representation"]

    agents = create_agent_population(agents_cfg)
    kb = MedicalKnowledgeBase()
    tasks = generate_nanda_tasks(kb, tasks_cfg)

    results = {}
    for schema in exp_cfg["schemas"]:
        registry = CapabilityRegistry(schema=schema)
        registry.register_agents(agents)
        domain = tasks[0]["nanda_domain"]
        matches = registry.search(domain)
        results[schema] = {
            "example_domain": domain,
            "matched_agents": matches,
        }

    output_path = base / "data" / "results" / "capability_representation.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
