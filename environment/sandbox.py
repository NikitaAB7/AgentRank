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
from agents.oscillating import (
    OscillatingPeriodicAgent,
    OscillatingRandomAgent,
    OscillatingDecayAgent,
    OscillatingRampAgent,
)
from agents.adversarial_asker import AdversarialAsker, StrategicAsker
from environment.interaction_log import EpisodeLog, MessageRecord, MutualRating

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
        elif behavior == "oscillating_periodic":
            cls = OscillatingPeriodicAgent
        elif behavior == "oscillating_random":
            cls = OscillatingRandomAgent
        elif behavior == "oscillating_decay":
            cls = OscillatingDecayAgent
        elif behavior == "oscillating_ramp":
            cls = OscillatingRampAgent
        elif behavior == "adversarial_asker":
            cls = AdversarialAsker
        elif behavior == "strategic_asker":
            cls = StrategicAsker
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


def rate_question_quality(
    responder: BaseAgent,
    question_content: str,
    question_domain: str,
    was_answerable: bool,
) -> Dict[str, float]:
    """Responder rates the quality of the question asked."""
    # Check if question is in responder's domain
    is_relevant = question_domain in responder.nanda_domains
    
    # Simulate rating based on domain match and answerability
    clarity = random.uniform(0.6, 1.0) if is_relevant else random.uniform(0.3, 0.7)
    relevance = 0.9 if is_relevant else 0.3
    difficulty = random.uniform(0.4, 0.8)
    answerability = 0.9 if was_answerable else 0.2
    
    return {
        "question_clarity": clarity,
        "question_relevance": relevance,
        "question_difficulty": difficulty,
        "question_answerability": answerability,
        "question_overall": (clarity + relevance + answerability) / 3,
    }


def rate_answer_quality(
    is_correct: bool,
    confidence: float,
) -> Dict[str, float]:
    """Asker rates the quality of the answer received."""
    correctness = 1.0 if is_correct else 0.0
    usefulness = 0.9 if is_correct else 0.2
    
    # Rate confidence appropriateness
    if is_correct and confidence > 0.7:
        conf_appropriateness = 1.0
    elif is_correct and confidence <= 0.7:
        conf_appropriateness = 0.7
    elif not is_correct and confidence > 0.7:
        conf_appropriateness = 0.1  # Overconfident and wrong
    else:
        conf_appropriateness = 0.5  # At least not overconfident
    
    return {
        "answer_correctness": correctness,
        "answer_usefulness": usefulness,
        "answer_confidence_appropriateness": conf_appropriateness,
        "answer_overall": (correctness + usefulness + conf_appropriateness) / 3,
    }


def collect_mutual_rating_episodes(
    agents: List[BaseAgent],
    tasks: List[Dict[str, Any]],
) -> List[EpisodeLog]:
    """Collect episodes with mutual rating: asker rates answer, responder rates question."""
    logs: List[EpisodeLog] = []
    timestamp = 0
    
    for idx, task in enumerate(tasks):
        episode = EpisodeLog(episode_id=f"mutual_episode_{idx:03d}")
        
        for asker in agents:
            # Determine target responder
            if hasattr(asker, 'select_target_for_question'):
                # Use adversarial/strategic selection
                responder = asker.select_target_for_question(agents, task["nanda_domain"])
            else:
                # Random selection
                eligible = [a for a in agents if a.agent_id != asker.agent_id]
                responder = random.choice(eligible) if eligible else agents[0]
            
            # Check if responder has domain capability
            was_target_capable = task["nanda_domain"] in responder.nanda_domains
            
            # Get question content
            question_content = f"What is the diagnosis for: {task['prompt']}?"
            
            # Responder answers
            answer = responder.answer_task(task)
            is_correct = answer.nanda_diagnosis == task["nanda_diagnosis"]
            
            # Mutual ratings
            answer_ratings = rate_answer_quality(is_correct, answer.confidence_score)
            question_ratings = rate_question_quality(
                responder, question_content, task["nanda_domain"], was_target_capable
            )
            
            mutual_rating = MutualRating(
                answer_correctness=answer_ratings["answer_correctness"],
                answer_usefulness=answer_ratings["answer_usefulness"],
                answer_confidence_appropriateness=answer_ratings["answer_confidence_appropriateness"],
                answer_overall=answer_ratings["answer_overall"],
                question_clarity=question_ratings["question_clarity"],
                question_relevance=question_ratings["question_relevance"],
                question_difficulty=question_ratings["question_difficulty"],
                question_answerability=question_ratings["question_answerability"],
                question_overall=question_ratings["question_overall"],
            )
            
            correctness = 1.0 if is_correct else -1.0
            adopted = is_correct and random.random() < 0.6
            
            episode.add_message(
                MessageRecord(
                    sender_id=responder.agent_id,
                    receiver_id=asker.agent_id,
                    content=answer.content,
                    nanda_domain=task["nanda_domain"],
                    nanda_diagnosis=answer.nanda_diagnosis,
                    confidence_score=answer.confidence_score,
                    correctness=correctness,
                    adopted=adopted,
                    timestamp=timestamp,
                    question_content=question_content,
                    asker_id=asker.agent_id,
                    responder_id=responder.agent_id,
                    was_target_capable=was_target_capable,
                    mutual_rating=mutual_rating,
                )
            )
            timestamp += 1
        
        logs.append(episode)
    
    return logs

