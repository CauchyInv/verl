# Copyright 2025 Context Learning Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Configuration classes for Context Learning extension.

Integrates with verl's configuration system using OmegaConf.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class MemoryConfig:
    """Memory system configuration."""

    # Storage settings
    storage_type: str = "chroma"  # "chroma", "faiss", "simple"
    persist_directory: str = "./memory_db"
    collection_name: str = "context-learning-memory"

    # Embedding settings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    embedding_device: str = "cuda"

    # Retrieval settings
    retrieval_budget_teacher: int = 1000  # High-effort for teacher
    retrieval_budget_student: int = 0  # Prompt-only for student
    score_threshold: float = 0.7
    max_retrieval_rounds: int = 3

    # Conflict resolution
    enable_conflict_resolution: bool = True
    conflict_strategy: str = "recency"  # "recency", "source_trust"

    # Memory management
    max_entries: int = 100000
    deduplicate: bool = True


@dataclass
class ContextDistillationConfig:
    """Context distillation configuration."""

    # Distillation settings
    loss_mode: str = "sdpo"
    full_logit_distillation: bool = True
    distillation_topk: Optional[int] = 100
    distillation_add_tail: bool = True
    alpha: float = 0.5  # 0.0=forward KL, 1.0=reverse KL, 0.5=JSD
    is_clip: float = 2.0

    # Teacher update
    teacher_regularization: str = "ema"  # "ema" or "trust-region"
    teacher_update_rate: float = 0.05

    # Reprompting settings
    max_reprompt_len: int = 10240
    reprompt_template: str = (
        "{prompt}{solution}{feedback}\n\nCorrectly solve the original question."
    )
    solution_template: str = "\n\nCorrect solution:\n\n{successful_previous_attempt}"
    feedback_template: str = (
        "\n\nThe following is feedback from your unsuccessful earlier attempt:\n\n{feedback_raw}"
    )

    # Memory integration
    include_memory_in_reprompt: bool = True
    success_reward_threshold: float = 0.5
    dont_reprompt_on_self_success: bool = True
    remove_thinking_from_demonstration: bool = True


@dataclass
class ContextLearningActorConfig:
    """Actor configuration with context learning support."""

    # Inherits from verl's ActorConfig
    # Additional fields for context learning

    # Memory-aware generation
    use_memory_for_teacher: bool = True
    use_memory_for_student: bool = False  # Student is prompt-only by default

    # Teacher effort level
    teacher_effort_level: str = "high"  # "high" or "low"

    # Student effort level
    student_effort_level: str = "low"


# Register with verl's config system
# This will be used in config files via OmegaConf
