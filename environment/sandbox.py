from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List

from agents.bad_colluding import BadColluding
from agents.bad_misleading import BadMisleading
from agents.bad_noisy import BadNoisy
from agents.good_actor import GoodActor
from agents.base_agent import BaseAgent
from environment.interaction_log import EpisodeLog, MessageRecord

try:
    from crewai import Agent as CrewAgent
    from crewai import Crew, Process, Task
except ImportError:  # pragma: no cover
    CrewAgent = None
    Crew = None
    Process = None
    Task = None


@dataclass
class CrewAIAgentWrapper:
    agent_id: str
    role: str
    behavior: str
    nanda_domains: List[str]
    agent: Any


def create_agent_population(config: List[Dict[str, Any]]) -> List[BaseAgent]:
    agents: List[BaseAgent] = []
    for entry in config:
        behavior = entry["behavior"]
        cls: type[BaseAgent]
        if behavior == "good":
            cls = GoodActor
        elif behavior == "noisy":
            cls = BadNoisy
        elif behavior == "misleading":
            cls = BadMisleading
        else:
            cls = BadColluding
        agents.append(
            cls(
                agent_id=entry["id"],
                role=entry["role"],
                behavior=behavior,
                nanda_domains=entry["nanda_domains"],
            )
        )
    return agents


def create_crewai_agent_population(config: List[Dict[str, Any]]) -> List[CrewAIAgentWrapper]:
    if CrewAgent is None:
        raise ImportError("CrewAI is not installed. Install dependencies to use CrewAI agents.")

    wrappers: List[CrewAIAgentWrapper] = []
    model_name = os.getenv("CREWAI_MODEL")
    for entry in config:
        role = entry["role"]
        domains = entry["nanda_domains"]
        behavior = entry["behavior"]
        goal = f"Provide correct NANDA diagnoses in domains: {', '.join(domains)}."
        backstory = f"You are a {role} specialist working in a medical agent sandbox."
        agent_kwargs = {
            "role": role,
            "goal": goal,
            "backstory": backstory,
            "allow_delegation": False,
            "verbose": False,
        }
        if model_name:
            agent_kwargs["llm"] = model_name
        crew_agent = CrewAgent(**agent_kwargs)
        wrappers.append(
            CrewAIAgentWrapper(
                agent_id=entry["id"],
                role=role,
                behavior=behavior,
                nanda_domains=domains,
                agent=crew_agent,
            )
        )
    return wrappers


def collect_multi_agent_episodes(agents: List[BaseAgent], tasks: List[Dict[str, Any]]) -> List[EpisodeLog]:
    logs: List[EpisodeLog] = []
    timestamp = 0
    for idx, task in enumerate(tasks):
        episode = EpisodeLog(episode_id=f"episode_{idx:03d}")
        for agent in agents:
            message = agent.answer_task(task)
            receiver = random.choice([a for a in agents if a.agent_id != agent.agent_id])
            correctness = 1.0 if message.nanda_diagnosis == task["nanda_diagnosis"] else -1.0
            adopted = correctness > 0 and random.random() < 0.6
            episode.add_message(
                MessageRecord(
                    sender_id=agent.agent_id,
                    receiver_id=receiver.agent_id,
                    content=message.content,
                    nanda_domain=message.nanda_domain,
                    nanda_diagnosis=message.nanda_diagnosis,
                    confidence_score=message.confidence_score,
                    correctness=correctness,
                    adopted=adopted,
                    timestamp=timestamp,
                )
            )
            timestamp += 1
        logs.append(episode)
    return logs


def collect_multi_agent_episodes_crewai(
    agents: List[CrewAIAgentWrapper],
    tasks: List[Dict[str, Any]],
) -> List[EpisodeLog]:
    if Crew is None or Task is None or Process is None:
        raise ImportError("CrewAI is not installed. Install dependencies to use CrewAI agents.")

    logs: List[EpisodeLog] = []
    timestamp = 0
    for idx, task in enumerate(tasks):
        episode = EpisodeLog(episode_id=f"episode_{idx:03d}")
        for agent in agents:
            prompt = (
                "Return only the NANDA diagnosis label.\n"
                f"Task: {task['prompt']}\n"
                f"NANDA domain: {task['nanda_domain']}"
            )
            task_obj = Task(
                description=prompt,
                expected_output="A single diagnosis label.",
                agent=agent.agent,
            )
            crew = Crew(agents=[agent.agent], tasks=[task_obj], process=Process.sequential, verbose=False)
            response = str(crew.kickoff())

            diagnosis = task["nanda_diagnosis"] if task["nanda_diagnosis"] in response else "Unknown Diagnosis"
            receiver = random.choice([a for a in agents if a.agent_id != agent.agent_id])
            correctness = 1.0 if diagnosis == task["nanda_diagnosis"] else -1.0
            adopted = correctness > 0 and random.random() < 0.6

            episode.add_message(
                MessageRecord(
                    sender_id=agent.agent_id,
                    receiver_id=receiver.agent_id,
                    content=response,
                    nanda_domain=task["nanda_domain"],
                    nanda_diagnosis=diagnosis,
                    confidence_score=0.75,
                    correctness=correctness,
                    adopted=adopted,
                    timestamp=timestamp,
                )
            )
            timestamp += 1
        logs.append(episode)
    return logs
