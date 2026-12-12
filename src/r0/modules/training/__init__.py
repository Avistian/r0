"""Bounded synthetic learning with explicit progress and recovery."""

from r0.modules.training.lib.budget import Budget as _Budget
from r0.modules.training.lib.budget import memory_bytes as memory_bytes
from r0.modules.training.lib.budget import request_stop as request_stop
from r0.modules.training.lib.checkpoints import load_checkpoint as load_checkpoint
from r0.modules.training.lib.checkpoints import resolve_checkpoint as resolve_checkpoint
from r0.modules.training.lib.contracts import StepRecord as StepRecord
from r0.modules.training.lib.contracts import TaskSource as TaskSource
from r0.modules.training.lib.contracts import TrainingConfig as TrainingConfig
from r0.modules.training.lib.contracts import VerificationProfile as VerificationProfile
from r0.modules.training.lib.contracts import verification_config as verification_config
from r0.modules.training.lib.diagnostics import evaluate_episodes as evaluate_episodes
from r0.modules.training.lib.diagnostics import learning_curve_point as learning_curve_point
from r0.modules.training.lib.execution import run_training as run_training
from r0.modules.training.lib.loss import query_loss as query_loss
from r0.modules.training.lib.official_source import TabICLv2TaskSource as TabICLv2TaskSource
from r0.modules.training.lib.report import write_report as _write_report
from r0.modules.training.lib.sampling import controlled_episode as controlled_episode
from r0.modules.training.lib.trainer import Trainer as Trainer
from r0.modules.training.lib.verification import run_learning_stage as run_learning_stage
from r0.modules.training.lib.verification import verify_training as verify_training

write_training_report = _write_report

ExecutionBudget = _Budget
