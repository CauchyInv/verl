# Context Learning 与 verl 集成指南

本文档说明如何将 Context Learning 功能集成到 verl 训练流水线中。

## 集成方式

有两种集成方式：

### 方式 1: 最小侵入式集成（推荐）

仅通过配置和扩展现有功能，不修改 verl 核心代码。

#### 步骤 1: 创建 Context Learning 配置文件

在 `examples/context_learning/` 下创建配置：

```yaml
# examples/context_learning/memory_compression.yaml
defaults:
  - sdpo_trainer
  - user
  - _self_

project_name: "context-learning"
experiment_name: "memory-compression"

# Model settings
actor_rollout_ref:
  model:
    path: "Qwen/Qwen2.5-7B-Instruct"
    use_fsdp: true
    trust_remote_code: false

  # Teacher (high-effort rollout) settings
  rollout:
    n: 8
    temperature: 0.8
    # 重要：设置 rollout 的 effort level
    effort_level: "high"  # 或 "low"

  # Student settings
  actor:
    policy_loss:
      loss_mode: sdpo  # 使用 self-distillation
    self_distillation:
      full_logit_distillation: true
      distillation_topk: 100
      distillation_add_tail: true
      alpha: 0.5  # JSD
      teacher_update_rate: 0.05
      teacher_regularization: ema

      # Context Learning 特定配置
      max_reprompt_len: 10240
      success_reward_threshold: 0.5
      dont_reprompt_on_self_success: true
      remove_thinking_from_demonstration: true

      # 关键：使用记忆作为 "solution"
      reprompt_template: |-
        {prompt}{solution}

        Correctly solve the original question.

# Memory system settings（通过环境变量传递）
data:
  memory_retrieval_enabled: true
  memory_effort_level: "high"  # Teacher 使用 "high", Student 使用 "low"

trainer:
  # 继承 verl 的 trainer 配置
  project_name: "context-learning"
  exp_name: "memory-compression"
  logger: [console, wandb]
  group_name: "context-learning-experiments"
```

#### 步骤 2: 创建自定义 Rollout Worker

在 `examples/context_learning/` 下创建自定义 worker：

```python
# examples/context_learning/memory_rollout_worker.py
from verl import DataProto
from verl.workers.rollout import vLLMRollout
import ray

@ray.remote(num_gpus=1)
class ContextLearningRolloutWorker(vLLMRollout):
    """
    Memory-aware rollout worker for Context Learning.

    Extends verl's vLLMRollout to add memory retrieval.
    """

    def __init__(self, *args, memory_system=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.memory_system = memory_system

    def rollout(self, prompts: list, **kwargs):
        """
        Override rollout to add memory retrieval.

        对于 high effort（teacher）：
        1. 从 memory system 检索相关记忆
        2. 将记忆添加到 prompt 中

        对于 low effort（student）：
        直接使用原始 prompt
        """
        effort_level = kwargs.get("effort_level", "low")

        if effort_level == "high" and self.memory_system:
            # 添加记忆上下文
            enhanced_prompts = []
            for prompt in prompts:
                memory_context, _ = self.memory_system.retrieve_for_context_learning(
                    query=prompt,
                    user_id=None,  # 可从 prompts 获取 user_id
                    effort="high",
                )
                if memory_context:
                    enhanced_prompt = f"{prompt}\n\nRelevant Memory:\n{memory_context}"
                else:
                    enhanced_prompt = prompt
                enhanced_prompts.append(enhanced_prompt)

            # 使用增强的 prompts 进行 rollout
            return super().rollout(prompts=enhanced_prompts, **kwargs)
        else:
            # Low effort 或无 memory system，直接 rollout
            return super().rollout(prompts=prompts, **kwargs)
```

#### 步骤 3: 创建训练脚本

```python
# examples/context_learning/train_context_learning.py
import ray
from verl import DataProto
from verl.trainer.ppo.ray_trainer import PPORayTrainer

from verl.extensions.context_learning import (
    get_memory_system,
    MemoryConfig,
)

def main():
    # 初始化 Ray
    ray.init()

    # 初始化 memory system
    memory_config = MemoryConfig(
        storage_type="chroma",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        retrieval_budget_teacher=1000,
        retrieval_budget_student=0,  # Student 是 prompt-only
    )
    memory_system = get_memory_system(memory_config)

    # 创建带有 memory 的 rollout workers
    @ray.remote(num_gpus=1)
    class MemoryRolloutWorker:
        def __init__(self):
            from examples.context_learning.memory_rollout_worker import ContextLearningRolloutWorker
            self.worker = ContextLearningRolloutWorker(
                config=...,
                memory_system=memory_system,
            )

        def rollout(self, prompts, effort_level):
            return self.worker.rollout(prompts, effort_level=effort_level)

    # 创建 workers
    workers = [MemoryRolloutWorker.remote() for _ in range(4)]

    # 使用 verl 的 PPO Ray Trainer
    trainer = PPORayTrainer(
        config=...,  # 从 config 文件加载
        tokenizer=...,
        role_worker_mapping={
            # 使用自定义的 rollout worker
            Role.ActorRollout: MemoryRolloutWorker,
        },
        resource_pool_manager=...,
    )

    # 训练
    trainer.fit()

if __name__ == "__main__":
    main()
```

### 方式 2: 修改 verl 核心代码（更深度集成）

如果需要更深度的集成，可以修改 verl 的核心文件：

#### 修改 1: 扩展 `_maybe_build_self_distillation_batch`

在 `verl/trainer/ppo/ray_trainer.py` 的 `_maybe_build_self_distillation_batch` 方法中添加记忆支持：

```python
# 在 verl/trainer/ppo/ray_trainer.py 中修改

def _maybe_build_self_distillation_batch(
    self,
    batch: DataProto,
    reward_tensor: torch.Tensor,
    reward_extra_infos_dict: Optional[dict[str, list]] = None,
) -> Optional[tuple[DataProto, dict[str, float]]]:
    self_distillation_cfg = self.config.actor_rollout_ref.actor.get("self_distillation", None)
    loss_mode = self.config.actor_rollout_ref.actor.policy_loss.get("loss_mode", "vanilla")

    # ... 现有代码 ...

    # ===== 新增：Memory 集成 =====
    if hasattr(self, 'memory_system'):
        # 使用 memory 作为 solution（替代成功解）
        for i in range(batch_size):
            prompt = prompt_texts[i]
            memory_context, metadata = self.memory_system.retrieve_for_context_learning(
                query=prompt,
                user_id=batch.non_tensor_batch.get("uid", [None])[i],
                effort="high",  # Teacher 使用高 effort
            )

            # 用记忆 context 替代 solution_strs[i]
            if memory_context:
                solution_strs[i] = memory_context
            else:
                solution_strs[i] = None

        # 更新 metrics
        metrics.update({
            "self_distillation/memory_used_fraction": sum(1 for s in solution_strs if s) / batch_size,
            "self_distillation/avg_context_length": np.mean([len(s) for s in solution_strs if s or [0]]),
        })
    # ===== 新增结束 =====

    # ... 其余现有代码 ...
```

#### 修改 2: 在 Trainer 中初始化 Memory System

在 `PPORayTrainer.__init__` 中添加：

```python
# 在 verl/trainer/ppo/ray_trainer.py 中修改

class PPORayTrainer:
    def __init__(self, ...):
        # ... 现有初始化 ...

        # ===== 新增：Memory System 初始化 =====
        if config.data.get("memory_retrieval_enabled", False):
            from verl.extensions.context_learning import get_memory_system, MemoryConfig

            memory_config = MemoryConfig(
                storage_type=config.data.get("memory_storage_type", "chroma"),
                embedding_model=config.data.get("memory_embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
                retrieval_budget_teacher=config.data.get("memory_retrieval_budget_teacher", 1000),
                retrieval_budget_student=config.data.get("memory_retrieval_budget_student", 0),
            )

            # 获取分布式 rank 和 world_size
            rank = ray.get_runtime_context().get_node_id()
            world_size = len(ray.nodes())

            self.memory_system = get_memory_system(memory_config, rank, world_size)
        else:
            self.memory_system = None
        # ===== 新增结束 =====

        # ... 其余初始化 ...
```

## 使用流程

### 1. 准备记忆数据

```python
from verl.extensions.context_learning import get_memory_system, MemoryConfig

# 初始化 memory system
memory_config = MemoryConfig(
    storage_type="chroma",
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
)
memory_system = get_memory_system(memory_config)

# 添加记忆
memory_system.add_memory(
    content="User prefers concise responses",
    memory_type="preference",
    user_id="user_1",
)
```

### 2. 运行 Context Learning 训练

```bash
cd /cluster/home1/linwenze/code/verl

# 使用配置文件训练
python -m verl.trainer.main_ppo \
    config examples/context_learning/memory_compression.yaml \
    trainer.project_name context-learning \
    trainer.exp_name memory-compression \
    data.memory_retrieval_enabled true
```

### 3. 评估压缩效果

```python
from verl.extensions.context_learning import get_memory_system, MemoryConfig

# 初始化
memory_system = get_memory_system(memory_config)

# 评估：prompt-only vs with-memory
# prompt_only：不使用记忆检索
# with_memory：使用记忆检索
```

## 关键修改点总结

| 文件 | 修改内容 | 用途 |
|------|---------|------|
| `verl/trainer/ppo/ray_trainer.py` | 添加 memory_system 初始化 | 在训练中使用记忆系统 |
| `verl/trainer/ppo/ray_trainer.py` | 修改 `_maybe_build_self_distillation_batch` | 用记忆作为 reprompt 的 solution |
| `examples/context_learning/` | 创建配置和 worker | 最小侵入式集成 |
| `verl/trainer/config/actor/actor.yaml` | 添加 context_learning 配置节 | 支持 Context Learning 配置 |

## 优势

1. **最小侵入**：不修改 verl 核心逻辑，只扩展接口
2. **保持兼容**：不影响现有 verl 功能
3. **渐进式**：可以先小范围测试，再逐步推广
4. **易于维护**：Context Learning 代码独立在扩展模块中

## 下一步

1. 创建 `examples/context_learning/` 目录
2. 实现完整的训练脚本
3. 添加评估和可视化工具
4. 编写使用文档和教程
