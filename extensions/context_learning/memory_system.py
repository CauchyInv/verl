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
Memory System for verl Context Learning extension.

Integrates with verl's distributed training infrastructure.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist

from verl.extensions.context_learning.config import MemoryConfig


@dataclass
class MemoryEntry:
    """A single memory entry."""

    content: str
    memory_type: str  # "preference", "fact", "procedural"
    user_id: str
    timestamp: float
    metadata: Dict[str, Any]
    embedding: Optional[np.ndarray] = None


class VerlMemorySystem:
    """
    Memory system integrated with verl's distributed training.

    Supports synchronization across distributed workers.
    """

    def __init__(self, config: MemoryConfig, rank: int = 0, world_size: int = 1):
        self.config = config
        self.rank = rank
        self.world_size = world_size

        # Initialize embedding model (only on rank 0, then broadcast)
        if rank == 0:
            try:
                from sentence_transformers import SentenceTransformer

                self.embedding_model = SentenceTransformer(
                    config.embedding_model, device=config.embedding_device
                )
            except ImportError:
                print(
                    "sentence-transformers not available, using dummy embeddings"
                )
                self.embedding_model = None
        else:
            self.embedding_model = None

        # Synchronize initialization
        if dist.is_initialized():
            dist.barrier()

        # Memory storage (each worker keeps its own copy)
        self.entries: List[MemoryEntry] = []
        self.user_memories: Dict[str, List[int]] = defaultdict(list)

        # Statistics
        self.stats = {
            "total_entries": 0,
            "retrieval_count": 0,
            "context_lengths": [],
        }

    def add_memory(
        self,
        content: str,
        memory_type: str,
        user_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add a memory entry."""
        if metadata is None:
            metadata = {}

        entry = MemoryEntry(
            content=content,
            memory_type=memory_type,
            user_id=user_id,
            timestamp=np.datetime64("now").astype(float),
            metadata=metadata,
        )

        # Compute embedding if available
        if self.embedding_model is not None:
            entry.embedding = self.embedding_model.encode(
                content, convert_to_numpy=True
            )

        # Store entry
        idx = len(self.entries)
        self.entries.append(entry)
        self.user_memories[user_id].append(idx)

        self.stats["total_entries"] += 1

    def retrieve_for_context_learning(
        self,
        query: str,
        user_id: Optional[str] = None,
        effort: str = "high",
        return_metadata: bool = True,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """
        Retrieve memory for context learning.

        This method is designed to be called by verl's rollout workers.

        Args:
            query: Query string to search for relevant memories
            user_id: User ID to filter memories
            effort: "high" or "low" effort level
            return_metadata: Whether to return retrieval metadata

        Returns:
            Tuple of (context_string, metadata_dict or None)
        """
        # Determine retrieval budget based on effort
        if effort == "high":
            k = self.config.retrieval_budget_teacher
            enable_conflict_resolution = True
        else:
            k = self.config.retrieval_budget_student
            enable_conflict_resolution = False

        if k == 0:
            # No memory retrieval (prompt-only)
            if return_metadata:
                metadata = {
                    "num_retrieved": 0,
                    "context_length": 0,
                    "effort_level": effort,
                }
                return "", metadata
            return "", None

        # Get query embedding
        if self.embedding_model is None:
            # Fallback to keyword matching
            return self._keyword_retrieve(
                query, user_id, k, enable_conflict_resolution, return_metadata
            )

        query_embedding = self.embedding_model.encode(query, convert_to_numpy=True)

        # Filter by user_id if provided
        if user_id:
            candidate_indices = self.user_memories.get(user_id, [])
            candidate_entries = [self.entries[i] for i in candidate_indices]
        else:
            candidate_entries = self.entries

        # Compute similarities
        similarities = []
        for entry in candidate_entries:
            if entry.embedding is None:
                similarities.append(0.0)
            else:
                sim = np.dot(query_embedding, entry.embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(entry.embedding)
                    + 1e-8
                )
                similarities.append(sim)

        # Get top-k indices
        top_indices = np.argsort(similarities)[-k:][::-1]
        retrieved_entries = [candidate_entries[i] for i in top_indices]

        # Filter by score threshold
        threshold = self.config.score_threshold
        retrieved_entries = [
            e
            for e, s in zip(retrieved_entries, similarities[top_indices])
            if s >= threshold
        ]

        # Conflict resolution if enabled
        if enable_conflict_resolution and self.config.enable_conflict_resolution:
            retrieved_entries = self._resolve_conflicts(retrieved_entries)

        # Build context string
        context = self._build_context(retrieved_entries)

        # Update stats
        self.stats["retrieval_count"] += 1
        self.stats["context_lengths"].append(len(context))

        if return_metadata:
            metadata = {
                "num_retrieved": len(retrieved_entries),
                "context_length": len(context),
                "effort_level": effort,
            }
            return context, metadata

        return context, None

    def _resolve_conflicts(self, entries: List[MemoryEntry]) -> List[MemoryEntry]:
        """Resolve conflicts among retrieved entries."""
        if self.config.conflict_strategy == "recency":
            # Sort by timestamp, most recent first
            entries = sorted(entries, key=lambda e: e.timestamp, reverse=True)
        elif self.config.conflict_strategy == "source_trust":
            # Could implement source trust scoring
            pass
        return entries

    def _build_context(self, entries: List[MemoryEntry]) -> str:
        """Build context string from retrieved entries."""
        if not entries:
            return ""

        context_parts = []
        for entry in entries:
            context_parts.append(
                f"[{entry.memory_type.upper()}] {entry.content}"
            )

        return "\n\n".join(context_parts)

    def _keyword_retrieve(
        self,
        query: str,
        user_id: Optional[str],
        k: int,
        enable_conflict_resolution: bool,
        return_metadata: bool,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Fallback keyword retrieval when embeddings are unavailable."""
        query_words = set(query.lower().split())

        # Filter by user_id
        if user_id:
            candidate_indices = self.user_memories.get(user_id, [])
            candidate_entries = [self.entries[i] for i in candidate_indices]
        else:
            candidate_entries = self.entries

        # Score by keyword overlap
        scored_entries = []
        for entry in candidate_entries:
            entry_words = set(entry.content.lower().split())
            overlap = len(query_words & entry_words)
            scored_entries.append((overlap, entry))

        # Sort by score and take top-k
        scored_entries.sort(key=lambda x: x[0], reverse=True)
        retrieved_entries = [e for _, e in scored_entries[:k]]

        # Conflict resolution
        if enable_conflict_resolution and self.config.enable_conflict_resolution:
            retrieved_entries = self._resolve_conflicts(retrieved_entries)

        context = self._build_context(retrieved_entries)

        if return_metadata:
            metadata = {
                "num_retrieved": len(retrieved_entries),
                "context_length": len(context),
                "effort_level": "low",
            }
            return context, metadata

        return context, None

    def get_stats(self) -> Dict[str, Any]:
        """Get memory system statistics."""
        stats = self.stats.copy()
        if stats["context_lengths"]:
            import numpy as np

            stats["avg_context_length"] = float(
                np.mean(stats["context_lengths"])
            )
            stats["max_context_length"] = float(
                np.max(stats["context_lengths"])
            )

        # Sync stats across workers
        if dist.is_initialized():
            for key in ["total_entries", "retrieval_count"]:
                if key in stats:
                    # All-reduce sum
                    tensor = torch.tensor(stats[key], device="cuda")
                    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
                    stats[key] = tensor.item() / self.world_size

        return stats

    def reset(self):
        """Reset memory system (for testing)."""
        self.entries.clear()
        self.user_memories.clear()
        self.stats = {"total_entries": 0, "retrieval_count": 0, "context_lengths": []}


# Singleton instance for verl integration
_memory_system: Optional[VerlMemorySystem] = None


def get_memory_system(
    config: MemoryConfig, rank: int = 0, world_size: int = 1
) -> VerlMemorySystem:
    """Get or create the memory system singleton."""
    global _memory_system
    if _memory_system is None:
        _memory_system = VerlMemorySystem(config, rank, world_size)
    return _memory_system


def reset_memory_system():
    """Reset the memory system singleton (for testing)."""
    global _memory_system
    _memory_system = None
