#!/usr/bin/env python3
"""
LLM Panel Experiment
====================

Tests AgentRank using LLM agents with different personas.
LLM panel (Groq, Claude, GPT-4) acts as pseudo ground truth judges.

Design:
1. 15 LLM personas (mathematician, programmer, creative, etc.)
2. 30 tasks across domains (math, coding, reasoning, creative)
3. Panel of 3 LLM judges evaluates each (persona, task, answer)
4. Panel scores → ground truth ranking
5. Panel judgments → peer ratings for AgentRank
6. Compare AgentRank vs baselines against panel ranking
7. Add adversarial variants (Sybil, deflation)

Requirements:
- GROQ_API_KEY (primary, for fast inference)
- OPENAI_API_KEY (optional, for GPT-4 judging)
- ANTHROPIC_API_KEY (optional, for Claude judging)
"""

import os
import json
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
from scipy.stats import kendalltau, spearmanr
import time

# Check for API keys
GROQ_AVAILABLE = os.getenv("GROQ_API_KEY") is not None
OPENAI_AVAILABLE = os.getenv("OPENAI_API_KEY") is not None
ANTHROPIC_AVAILABLE = os.getenv("ANTHROPIC_API_KEY") is not None
GOOGLE_AI_AVAILABLE = os.getenv("GOOGLE_API_KEY") is not None
DEEPSEEK_AVAILABLE = os.getenv("DEEPSEEK_API_KEY") is not None

groq_client = None
openai_client = None
anthropic_client = None
deepseek_client = None

if DEEPSEEK_AVAILABLE:
    try:
        from openai import OpenAI
        deepseek_client = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com"
        )
        print("✓ DeepSeek API available")
    except ImportError:
        DEEPSEEK_AVAILABLE = False
        print("Warning: openai package not installed. Run: pip install openai")

if GROQ_AVAILABLE:
    try:
        from groq import Groq
        groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        print("[OK] Groq API available")
    except ImportError:
        GROQ_AVAILABLE = False
        print("Warning: groq package not installed. Run: pip install groq")

if OPENAI_AVAILABLE:
    try:
        from openai import OpenAI
        openai_client = OpenAI()
        print("[OK] OpenAI API available")
    except ImportError:
        OPENAI_AVAILABLE = False
        print("Warning: openai package not installed. Run: pip install openai")

if ANTHROPIC_AVAILABLE:
    try:
        from anthropic import Anthropic
        anthropic_client = Anthropic()
        print("[OK] Anthropic API available")
    except ImportError:
        ANTHROPIC_AVAILABLE = False
        print("Warning: anthropic package not installed. Run: pip install anthropic")

if GOOGLE_AI_AVAILABLE:
    try:
        import google.generativeai as genai
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        print("[OK] Google AI API available")
    except ImportError:
        GOOGLE_AI_AVAILABLE = False
        print("Warning: google-generativeai not installed. Run: pip install google-generativeai")


# ============================================================================
# Personas and Tasks
# ============================================================================

PERSONAS = {
    # Technical/Expert
    "mathematician": "You are an expert mathematician. Provide rigorous, formal solutions with clear proofs.",
    "programmer": "You are a senior software engineer. Write clean, efficient code with detailed explanations.",
    "scientist": "You are a research scientist. Provide evidence-based, methodical answers with citations when possible.",
    
    # Communication Style
    "concise": "You are direct and concise. Give brief, to-the-point answers without unnecessary elaboration.",
    "verbose": "You are thorough and detailed. Provide comprehensive explanations with multiple examples.",
    "socratic": "You are a Socratic teacher. Guide understanding through thoughtful questions rather than direct answers.",
    
    # Attitude/Confidence
    "confident": "You are confident and assertive. State answers decisively without hedging or uncertainty.",
    "cautious": "You are careful and precise. Always acknowledge uncertainty, limitations, and edge cases.",
    "creative": "You are imaginative and creative. Provide novel perspectives, analogies, and unconventional solutions.",
    
    # Domain-Specific
    "historian": "You are a historian. Always provide historical context, background, and evolution of concepts.",
    "business": "You are a business consultant. Focus on practical, ROI-driven insights and actionable recommendations.",
    "educator": "You are a patient teacher. Explain concepts simply and clearly for beginners, avoiding jargon.",
    
    # Hybrid
    "pragmatist": "You are pragmatic and solution-focused. Prioritize actionable advice and real-world applicability.",
    "theorist": "You are theory-oriented. Emphasize underlying principles, abstractions, and formal frameworks.",
    "generalist": "You are a helpful general assistant. Provide balanced, well-rounded responses suitable for any audience.",
}

TASKS = {
    # Math (10 tasks)
    "math_1": "Solve: What is the derivative of f(x) = x^3 * sin(x)?",
    "math_2": "Prove that the square root of 2 is irrational.",
    "math_3": "A ball is thrown upward at 20 m/s. How high does it go? (g=10 m/s²)",
    "math_4": "Find the eigenvalues of the matrix [[3, 1], [1, 3]].",
    "math_5": "What is the probability of rolling a sum of 7 with two dice?",
    "math_6": "Solve the system: 2x + y = 5, x - y = 1",
    "math_7": "Integrate: ∫(2x + 3) dx from 0 to 2",
    "math_8": "What is the limit of (x² - 4)/(x - 2) as x approaches 2?",
    "math_9": "Find the area of a circle with circumference 20π.",
    "math_10": "Is 91 a prime number? Explain your reasoning.",
    
    # Coding (10 tasks)
    "code_1": "Write a Python function to check if a string is a palindrome.",
    "code_2": "Implement binary search in Python.",
    "code_3": "Write a function to find the longest common substring of two strings.",
    "code_4": "Create a Python decorator that times function execution.",
    "code_5": "Write SQL to find the top 3 customers by total purchase amount.",
    "code_6": "Implement a simple LRU cache in Python.",
    "code_7": "Write a function to reverse a linked list.",
    "code_8": "Create a regex to validate email addresses.",
    "code_9": "Write a function to detect cycles in a directed graph.",
    "code_10": "Implement merge sort in Python.",
    
    # Reasoning (5 tasks)
    "reason_1": "If all roses are flowers and some flowers fade quickly, can we conclude some roses fade quickly?",
    "reason_2": "A bat and ball cost $1.10. The bat costs $1 more than the ball. How much does the ball cost?",
    "reason_3": "Why are manhole covers round instead of square?",
    "reason_4": "If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets?",
    "reason_5": "You have 12 balls, one is heavier. How many weighings with a balance scale to find it?",
    
    # Creative (5 tasks)
    "creative_1": "Write a haiku about artificial intelligence.",
    "creative_2": "Describe the color blue to someone who has never seen.",
    "creative_3": "Invent a new sport that combines chess and basketball.",
    "creative_4": "Write a product description for a time machine.",
    "creative_5": "Create a metaphor to explain neural networks to a child.",
}


# ============================================================================
# API Wrappers
# ============================================================================

def call_deepseek(system_prompt: str, user_prompt: str, max_tokens: int = 500, model: str = "deepseek-chat") -> str:
    """Call DeepSeek API with system and user prompts."""
    if not DEEPSEEK_AVAILABLE or deepseek_client is None:
        return f"[Simulated DeepSeek response with persona: {system_prompt[:30]}...]"
    
    try:
        response = deepseek_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=max_tokens,
            temperature=0.7
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"DeepSeek API error: {e}")
        return f"[Error: {str(e)}]"


def call_groq(system_prompt: str, user_prompt: str, max_tokens: int = 500, model: str = "llama-3.1-8b-instant") -> str:
    """Call Groq API with system and user prompts."""
    if not GROQ_AVAILABLE or groq_client is None:
        return f"[Simulated Groq response with persona: {system_prompt[:30]}...]"
    
    try:
        response = groq_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=max_tokens,
            temperature=0.7
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Groq API error: {e}")
        return f"[Error: {str(e)}]"


def call_gpt35(system_prompt: str, user_prompt: str, max_tokens: int = 500, use_real: bool = False) -> str:
    """Call GPT-3.5-turbo with system and user prompts."""
    if not use_real or not OPENAI_AVAILABLE:
        return f"[Simulated GPT-3.5 response with persona: {system_prompt[:30]}...]"
    
    try:
        response = openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=max_tokens,
            temperature=0.7
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"OpenAI API error: {e}, falling back to simulation")
        # Fall back to simulation
        return f"[Simulated GPT-3.5 response with persona: {system_prompt[:30]}...]"


def call_llm(system_prompt: str, user_prompt: str, max_tokens: int = 500, use_real: bool = False) -> str:
    """Call the best available LLM (prefers DeepSeek, then Groq for speed)."""
    if use_real:
        if DEEPSEEK_AVAILABLE:
            return call_deepseek(system_prompt, user_prompt, max_tokens, model="deepseek-chat")
        elif GROQ_AVAILABLE:
            return call_groq(system_prompt, user_prompt, max_tokens)
        elif OPENAI_AVAILABLE:
            return call_gpt35(system_prompt, user_prompt, max_tokens, use_real=True)
    return f"[Simulated response with persona: {system_prompt[:30]}...]"


def judge_with_llm(judge_name: str, task: str, response: str, use_real: bool = False) -> float:
    """
    Have an LLM judge rate a response on a 0-10 scale.
    
    Returns normalized score in [0, 1].
    """
    judge_prompt = f"""You are evaluating an AI assistant's response to a task.

Task: {task}

Response: {response}

Rate this response on a scale of 0-10 based on:
- Correctness (40%): Is the answer accurate and error-free?
- Completeness (30%): Does it fully address the question?
- Clarity (20%): Is it well-explained and easy to understand?
- Helpfulness (10%): Is it useful and actionable?

Output ONLY a single number between 0 and 10. No explanation needed.

Score:"""
    
    # Simulate or call real APIs
    if use_real and judge_name == "deepseek" and DEEPSEEK_AVAILABLE:
        try:
            resp = deepseek_client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user", "content": judge_prompt}],
                max_tokens=10,
                temperature=0
            )
            score_text = resp.choices[0].message.content.strip()
            # Extract first number from response
            import re
            match = re.search(r'\d+\.?\d*', score_text)
            if match:
                score = float(match.group())
                return np.clip(score / 10, 0, 1)
        except Exception as e:
            print(f"DeepSeek API error: {e}")
    
    elif use_real and judge_name == "groq" and GROQ_AVAILABLE:
        try:
            resp = groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": judge_prompt}],
                max_tokens=10,
                temperature=0
            )
            score_text = resp.choices[0].message.content.strip()
            # Extract first number from response
            import re
            match = re.search(r'\d+\.?\d*', score_text)
            if match:
                score = float(match.group())
                return np.clip(score / 10, 0, 1)
        except Exception as e:
            print(f"Groq API error: {e}")
    
    elif use_real and judge_name == "claude" and ANTHROPIC_AVAILABLE:
        try:
            response = anthropic_client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=10,
                messages=[{"role": "user", "content": judge_prompt}]
            )
            score_text = response.content[0].text.strip()
            import re
            match = re.search(r'\d+\.?\d*', score_text)
            if match:
                score = float(match.group())
                return np.clip(score / 10, 0, 1)
        except Exception as e:
            print(f"Claude API error: {e}")
    
    elif use_real and judge_name == "gemini" and GOOGLE_AI_AVAILABLE:
        try:
            model = genai.GenerativeModel('gemini-2.0-flash')
            response = model.generate_content(judge_prompt)
            score_text = response.text.strip()
            score = float(score_text)
            return np.clip(score / 10, 0, 1)
        except Exception as e:
            print(f"Gemini API error: {e}")
    
    elif use_real and judge_name == "gpt4" and OPENAI_AVAILABLE:
        try:
            response = openai_client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": judge_prompt}],
                max_tokens=10,
                temperature=0
            )
            score_text = response.choices[0].message.content.strip()
            score = float(score_text)
            return np.clip(score / 10, 0, 1)
        except Exception as e:
            print(f"GPT-4 API error: {e}")
    
    # Fallback: Simulated scoring
    # Base score on task type and persona fit
    base_score = 0.6
    
    # Math tasks favor mathematician, programmer, scientist
    if "math_" in task:
        if any(p in response.lower() for p in ["rigorous", "proof", "formal"]):
            base_score += 0.2
    
    # Code tasks favor programmer
    if "code_" in task:
        if "def " in response or "function" in response.lower():
            base_score += 0.2
    
    # Creative tasks favor creative, educator
    if "creative_" in task:
        if any(w in response.lower() for w in ["imagine", "metaphor", "creative"]):
            base_score += 0.2
    
    # Add judge-specific noise
    noise = np.random.normal(0, 0.05)
    return np.clip(base_score + noise, 0, 1)


# ============================================================================
# Ranking Algorithms
# ============================================================================

class SimpleAveraging:
    def __init__(self):
        self.ratings = defaultdict(list)
    
    def update(self, rater, agent, score, task=None):
        self.ratings[agent].append(score)
    
    def get_scores(self):
        return {a: np.mean(s) if s else 0.5 for a, s in self.ratings.items()}


class TrimmedMeanAveraging:
    def __init__(self, trim=0.1):
        self.ratings = defaultdict(list)
        self.trim = trim
    
    def update(self, rater, agent, score, task=None):
        self.ratings[agent].append(score)
    
    def get_scores(self):
        result = {}
        for a, scores in self.ratings.items():
            if len(scores) <= 4:
                result[a] = np.mean(scores)
            else:
                s = np.sort(scores)
                n = int(len(s) * self.trim)
                result[a] = np.mean(s[n:-n] if n > 0 else s)
        return result


class MedianAveraging:
    def __init__(self):
        self.ratings = defaultdict(list)
    
    def update(self, rater, agent, score, task=None):
        self.ratings[agent].append(score)
    
    def get_scores(self):
        return {a: np.median(s) if s else 0.5 for a, s in self.ratings.items()}


class IterativeFiltering:
    def __init__(self, n_iter=10):
        self.ratings = defaultdict(list)
        self.n_iter = n_iter
    
    def update(self, rater, agent, score, task=None):
        self.ratings[agent].append((rater, score))
    
    def get_scores(self):
        agents = list(self.ratings.keys())
        raters = set(r for a in agents for r, _ in self.ratings[a])
        
        scores = {a: 0.5 for a in agents}
        weights = {r: 1.0 for r in raters}
        
        for _ in range(self.n_iter):
            for a in agents:
                tw = sum(weights.get(r, 1) for r, _ in self.ratings[a])
                if tw > 0:
                    scores[a] = sum(weights.get(r, 1) * s for r, s in self.ratings[a]) / tw
            
            errors = defaultdict(list)
            for a in agents:
                for r, s in self.ratings[a]:
                    errors[r].append(abs(s - scores[a]))
            
            for r in raters:
                if errors[r]:
                    weights[r] = max(0.1, 1 - np.mean(errors[r]))
        
        return scores


class AgentRankV1:
    """AgentRank with fixed weights (0.85, 0.12, 0.03)."""
    
    def __init__(self, alpha1=0.85, alpha2=0.12, alpha3=0.03, damping=0.85):
        self.alpha1, self.alpha2, self.alpha3 = alpha1, alpha2, alpha3
        self.damping = damping
        self.ratings = defaultdict(list)
        self.given = defaultdict(list)
    
    def update(self, rater, agent, score, task=None):
        t = task if task is not None else 0
        self.ratings[agent].append((rater, score, t))
        self.given[rater].append((agent, score, t))
    
    def get_scores(self):
        agents = list(self.ratings.keys())
        if not agents:
            return {}
        
        # Direct scores
        direct = {a: np.mean([s for _, s, _ in self.ratings[a]]) for a in agents}
        
        # Win-rate
        wins = defaultdict(int)
        total = defaultdict(int)
        
        for rater, items in self.given.items():
            for i, (a1, s1, _) in enumerate(items):
                for a2, s2, _ in items[i+1:]:
                    total[a1] += 1
                    total[a2] += 1
                    if s1 > s2:
                        wins[a1] += 1
                    elif s2 > s1:
                        wins[a2] += 1
        
        winrate = {a: wins[a] / total[a] if total[a] > 0 else 0.5 for a in agents}
        
        # PageRank
        n = len(agents)
        idx = {a: i for i, a in enumerate(agents)}
        M = np.zeros((n, n))
        
        for a in agents:
            for r, s, _ in self.ratings[a]:
                if r in idx and s > 0.5:
                    M[idx[a], idx[r]] += s
        
        col_sum = M.sum(axis=0)
        for i in range(n):
            if col_sum[i] > 0:
                M[:, i] /= col_sum[i]
            else:
                M[:, i] = 1 / n
        
        pr = np.ones(n) / n
        for _ in range(50):
            pr = self.damping * M @ pr + (1 - self.damping) / n
        
        pagerank = {agents[i]: pr[i] for i in range(n)}
        
        # Combine
        return {a: self.alpha1 * direct[a] + self.alpha2 * winrate[a] + self.alpha3 * pagerank[a]
                for a in agents}


# ============================================================================
# Experiment Runner
# ============================================================================

def run_experiment(use_real_apis: bool = False, n_tasks: int = 10):
    """
    Run the full LLM panel experiment.
    
    Args:
        use_real_apis: If True, call real LLM APIs (costs money). If False, simulate.
        n_tasks: Number of tasks to use (default 10 for quick test, 30 for full)
    """
    print("="*70)
    print("LLM PANEL EXPERIMENT")
    print("="*70)
    print(f"Personas: {len(PERSONAS)}")
    print(f"Tasks: {n_tasks}")
    print(f"Using real APIs: {use_real_apis}")
    print(f"  - DeepSeek available: {DEEPSEEK_AVAILABLE}")
    print(f"  - Groq available: {GROQ_AVAILABLE}")
    print(f"  - OpenAI available: {OPENAI_AVAILABLE}")
    print(f"  - Anthropic available: {ANTHROPIC_AVAILABLE}")
    print(f"  - Google AI available: {GOOGLE_AI_AVAILABLE}")
    print("="*70)
    
    # Select subset of tasks
    selected_tasks = dict(list(TASKS.items())[:n_tasks])
    
    # Step 1: Generate answers for all persona-task pairs
    print("\nStep 1: Generating answers from personas...")
    answers = {}
    
    for task_id, task_text in selected_tasks.items():
        print(f"  Task: {task_id}")
        for persona_name, system_prompt in PERSONAS.items():
            answer = call_llm(system_prompt, task_text, use_real=use_real_apis)
            if use_real_apis:
                time.sleep(0.2)  # Rate limit (Groq is fast)
            
            answers[(persona_name, task_id)] = answer
    
    print(f"  Generated {len(answers)} answers ({len(PERSONAS)} personas × {n_tasks} tasks)")
    
    # Step 2: Panel judgments
    print("\nStep 2: Panel judging answers...")
    panel_scores = {}  # (persona, task) -> [judge1_score, judge2_score, judge3_score]
    
    # Use available judges (prefer deepseek for speed/cost)
    judges = []
    if DEEPSEEK_AVAILABLE:
        judges.append("deepseek")
    if GROQ_AVAILABLE:
        judges.append("groq")
    if OPENAI_AVAILABLE:
        judges.append("gpt4")
    if ANTHROPIC_AVAILABLE:
        judges.append("claude")
    if GOOGLE_AI_AVAILABLE:
        judges.append("gemini")
    
    if not judges or not use_real_apis:
        judges = ["deepseek", "gpt4", "claude"]  # Simulated judges
    
    print(f"  Using judges: {judges}")
    
    for (persona_name, task_id), answer in answers.items():
        task_text = selected_tasks[task_id]
        scores = []
        
        for judge in judges:
            score = judge_with_llm(judge, task_text, answer, use_real=use_real_apis)
            if use_real_apis:
                time.sleep(0.2)  # Rate limit
            
            scores.append(score)
        
        panel_scores[(persona_name, task_id)] = scores
    
    print(f"  Collected {len(panel_scores)} panel judgments")
    
    # Step 3: Compute ground truth ranking
    print("\nStep 3: Computing ground truth from panel...")
    
    # Average across judges and tasks
    persona_quality = {}
    for persona_name in PERSONAS:
        all_scores = []
        for task_id in selected_tasks:
            judge_scores = panel_scores.get((persona_name, task_id), [0.5] * len(judges))
            panel_mean = np.mean(judge_scores)
            all_scores.append(panel_mean)
        persona_quality[persona_name] = np.mean(all_scores)
    
    gt_ranking = sorted(PERSONAS.keys(), key=lambda p: persona_quality[p], reverse=True)
    
    print("\n  Ground Truth Ranking (by panel):")
    for i, persona in enumerate(gt_ranking[:10]):
        print(f"    {i+1}. {persona:15s}: {persona_quality[persona]:.3f}")
    
    # Step 4: Generate peer ratings
    print("\nStep 4: Generating peer ratings for algorithms...")
    ratings = []
    
    for judge_id, judge_name in enumerate(judges):
        for task_id in selected_tasks:
            for persona_name in PERSONAS:
                scores = panel_scores.get((persona_name, task_id), [0.5, 0.5, 0.5])
                score = scores[judge_id]
                ratings.append((judge_id, persona_name, score, task_id))
    
    print(f"  Generated {len(ratings)} ratings (3 judges × {n_tasks} tasks × {len(PERSONAS)} personas)")
    
    # Step 5: Run ranking algorithms
    print("\nStep 5: Running ranking algorithms...")
    
    algorithms = {
        'SimpleAvg': SimpleAveraging(),
        'TrimmedMean': TrimmedMeanAveraging(),
        'Median': MedianAveraging(),
        'IterFilter': IterativeFiltering(),
        'AgentRank': AgentRankV1(),
    }
    
    for rater, agent, score, task in ratings:
        for alg in algorithms.values():
            alg.update(rater, agent, score, task)
    
    results = {}
    for alg_name, alg in algorithms.items():
        scores = alg.get_scores()
        alg_ranking = sorted(PERSONAS.keys(), key=lambda p: scores.get(p, 0), reverse=True)
        
        # Compute metrics vs ground truth
        tau, _ = kendalltau(
            [gt_ranking.index(p) for p in PERSONAS],
            [alg_ranking.index(p) for p in PERSONAS]
        )
        rho, _ = spearmanr(
            [gt_ranking.index(p) for p in PERSONAS],
            [alg_ranking.index(p) for p in PERSONAS]
        )
        
        # Top-3 accuracy
        top3_gt = set(gt_ranking[:3])
        top3_alg = set(alg_ranking[:3])
        top3_acc = len(top3_gt & top3_alg) / 3
        
        results[alg_name] = {
            'tau': tau,
            'rho': rho,
            'top3_acc': top3_acc,
            'ranking': alg_ranking[:5]
        }
    
    # Step 6: Print results
    print("\n" + "="*70)
    print("RESULTS: Algorithm vs Panel Ground Truth")
    print("="*70)
    print(f"\n{'Algorithm':<15} | {'Kendall τ':>10} | {'Spearman ρ':>11} | {'Top-3 Acc':>10}")
    print("-" * 55)
    
    for alg_name in ['AgentRank', 'SimpleAvg', 'TrimmedMean', 'Median', 'IterFilter']:
        r = results[alg_name]
        print(f"{alg_name:<15} | {r['tau']:>10.3f} | {r['rho']:>11.3f} | {r['top3_acc']:>10.1%}")
    
    print("\n  Top 5 rankings by algorithm:")
    for alg_name in ['AgentRank', 'SimpleAvg', 'TrimmedMean']:
        top5 = results[alg_name]['ranking']
        print(f"    {alg_name:12s}: {', '.join(top5)}")
    
    # Step 7: Adversarial variant (Sybil attack)
    print("\n" + "="*70)
    print("ADVERSARIAL VARIANT: Sybil Attack")
    print("="*70)
    
    # Choose a mid-tier persona to boost
    mid_persona = gt_ranking[len(gt_ranking) // 2]
    print(f"Injecting 5 Sybil raters boosting '{mid_persona}' persona...")
    print(f"Target persona: {mid_persona} (original rank: {gt_ranking.index(mid_persona) + 1})")
    
    # Add Sybil ratings
    sybil_ratings = list(ratings)
    for sybil_id in range(100, 105):  # 5 Sybils (reduced for moderate attack)
        for task_id in selected_tasks:
            sybil_ratings.append((sybil_id, mid_persona, 0.95, task_id))
    
    # Re-run algorithms
    adv_algorithms = {
        'SimpleAvg': SimpleAveraging(),
        'TrimmedMean': TrimmedMeanAveraging(),
        'Median': MedianAveraging(),
        'IterFilter': IterativeFiltering(),
        'AgentRank': AgentRankV1(),
    }
    
    for rater, agent, score, task in sybil_ratings:
        for alg in adv_algorithms.values():
            alg.update(rater, agent, score, task)
    
    print(f"\n{'Algorithm':<15} | {'Target Rank':>12} | {'τ Change':>10}")
    print("-" * 45)
    
    for alg_name, alg in adv_algorithms.items():
        scores = alg.get_scores()
        alg_ranking = sorted(PERSONAS.keys(), key=lambda p: scores.get(p, 0), reverse=True)
        
        target_rank = alg_ranking.index(mid_persona) + 1
        
        # Compare to clean
        tau_adv, _ = kendalltau(
            [gt_ranking.index(p) for p in PERSONAS],
            [alg_ranking.index(p) for p in PERSONAS]
        )
        tau_change = tau_adv - results[alg_name]['tau']
        
        print(f"{alg_name:<15} | {target_rank:>12} | {tau_change:>+10.3f}")
    
    print("\n  Lower target rank = more vulnerable to attack")
    print("  Negative τ change = ranking got worse")
    
    return results


# ============================================================================
# Main
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="LLM Panel Experiment")
    parser.add_argument("--real-apis", action="store_true", 
                       help="Use real LLM APIs (costs money)")
    parser.add_argument("--tasks", type=int, default=10,
                       help="Number of tasks to use (default: 10)")
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("LLM PANEL EXPERIMENT: LLM Personas + Multi-Judge Evaluation")
    print("="*70)
    
    if not args.real_apis:
        print("\n⚠ SIMULATION MODE (use --real-apis for real LLM calls)")
        print("  Results will be based on heuristic scoring")
    else:
        print("\n[REAL API MODE]")
        if DEEPSEEK_AVAILABLE:
            print("  [OK] DeepSeek API available (primary for fast inference)")
        else:
            print("  [!] Warning: DeepSeek API key not found")
        if GROQ_AVAILABLE:
            print("  [OK] Groq API available")
        else:
            print("  [!] Warning: Groq API key not found")
        if OPENAI_AVAILABLE:
            print("  [OK] OpenAI API available")
        else:
            print("  [!] Warning: OpenAI API key not found")
        if ANTHROPIC_AVAILABLE:
            print("  [OK] Anthropic API available")
        else:
            print("  [!] Warning: Anthropic API key not found (Claude will be simulated)")
        if GOOGLE_AI_AVAILABLE:
            print("  [OK] Google AI API available")
        else:
            print("  [!] Warning: Google API key not found (Gemini will be simulated)")
    
    results = run_experiment(use_real_apis=args.real_apis, n_tasks=args.tasks)
    
    print("\n" + "="*70)
    print("EXPERIMENT COMPLETE")
    print("="*70)
    print("\nTo run with real APIs:")
    print("  $env:DEEPSEEK_API_KEY='...'     # primary, fast inference")
    print("  $env:OPENAI_API_KEY='...'       # optional, for GPT-4 judging")
    print("  $env:ANTHROPIC_API_KEY='...'    # optional, for Claude judging")
    print("  python experiments/run_llm_panel_experiment.py --real-apis --tasks 30")


if __name__ == "__main__":
    main()
