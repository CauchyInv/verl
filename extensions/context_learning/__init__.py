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
Context Learning Extension for verl.

This module extends verl to support Context Learning - transforming
context engineering into parameterized capabilities through self-distillation.
"""

from verl.extensions.context_learning.config import (
    ContextDistillationConfig,
    ContextLearningActorConfig,
    MemoryConfig,
)
from verl.extensions.context_learning.memory_system import (
    VerlMemorySystem,
    get_memory_system,
    reset_memory_system,
)

__all__ = [
    "MemoryConfig",
    "ContextDistillationConfig",
    "ContextLearningActorConfig",
    "VerlMemorySystem",
    "get_memory_system",
    "reset_memory_system",
]
