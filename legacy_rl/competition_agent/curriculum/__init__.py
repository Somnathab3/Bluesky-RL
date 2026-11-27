"""Adaptive curriculum and safety-margin reward package for AI4REAL-NET single-agent competition."""

from competition_agent.curriculum.config import CurriculumConfig, StageSpec
from competition_agent.curriculum.margin_reward import MarginRewardEnv
from competition_agent.curriculum.scheduler import CurriculumScheduler
from competition_agent.curriculum.evaluation import evaluate_curriculum_deterministic

__all__ = [
    "CurriculumConfig",
    "StageSpec",
    "MarginRewardEnv",
    "CurriculumScheduler",
    "evaluate_curriculum_deterministic",
]
