"""
AgentRank Agents Module

This module provides different agent implementations:

Prompt-guided agents (rule-based):
- GoodActor: High-quality, accurate responses
- BadNoisy: Inconsistent, noisy responses  
- BadMisleading: Confident but incorrect
- BadColluding: Coordinates with other agents
- Oscillating: Quality varies over time
"""

from .base_agent import BaseAgent, AgentMessage
from .good_actor import GoodActor
from .bad_noisy import BadNoisy
from .bad_misleading import BadMisleading
from .bad_colluding import BadColluding
from .oscillating import OscillatingAgent

__all__ = [
    # Base
    'BaseAgent',
    'AgentMessage',
    
    # Prompt-guided agents
    'GoodActor',
    'BadNoisy',
    'BadMisleading', 
    'BadColluding',
    'OscillatingAgent',
]
