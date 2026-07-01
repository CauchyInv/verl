# Logits-based GRPO Implementation (Top-K Version)

## Overview

This implementation adds a new policy loss function `grpo_logits` that uses logits relative values as rewards with **top-k token selection** in a GRPO-style optimization framework.

## Algorithm Details

### Key Idea (from original SFT code)

For each token position:
1. **Use the actual generated token as label** (not the ground truth)
2. **Select top-k tokens** from the model's prediction
3. **Compute reward for each top-k token**:
   ```
   reward_i = exp(-|logit_i - logit_label| / temperature)
   ```
   - Label token (actual generated): reward = 1.0
   - Other tokens: reward < 1.0 based on logit distance

4. **Compute per-position score**:
   ```
   score_t = Σ_{i∈topk} P(i) * reward_i
   ```

5. **Sequence-level score**:
   ```
   total_score = Σ_t score_t
   ```

6. **GRPO advantage**:
   ```
   A = (total_score - mean_group) / std_group
   ```

7. **Policy gradient loss**:
   ```
   loss = -E[log_prob * A]
   ```

### Comparison with Original SFT Code

| Aspect | Original SFT | This GRPO Implementation |
|--------|-------------|-------------------------|
| Label | Ground truth from data | **Actual generated token** |
| Scope | Top-k tokens | **Top-k tokens** (same) |
| Reward | `exp(-\|logit_diff\|/T)` | **Same** |
| Loss | `-Σ P(i) * r(i) * logP(i)` | `-E[logP * A]` (with GRPO) |
| Normalization | None | **Group-based (GRPO)** |

## Usage

### Configuration

Add to your actor config:

```yaml
actor:
  policy_loss:
    loss_mode: "grpo_logits"
    temperature: 5.0      # Temperature for reward decay (default: 5.0)
    topk: 10              # Number of top tokens to consider (default: 10)
    norm_adv_by_std: true # Whether to normalize by std (default: true)
```

### Example Flow

```python
# 1. Rollout: Generate response tokens
responses = model.generate(prompts)  # e.g., ["hello", "world", ...]

# 2. For each position, get top-k tokens and compute rewards
# Position 0: actual="hello"
#   top-k: ["hello"(logit=5.0), "world"(logit=3.0), "foo"(logit=1.0)]
#   rewards: [exp(-0/5)=1.0, exp(-2/5)=0.67, exp(-4/5)=0.45]
#   score = P("hello")*1.0 + P("world")*0.67 + P("foo")*0.45

# 3. Sum across positions → sequence_score
# 4. Apply GRPO: A = (score - mean_group) / std_group
# 5. Loss = -log_prob * A
```

## Implementation Details

### Key Functions

#### `compute_topk_logits_rewards_and_scores(logits, responses, response_mask, topk, temperature)`
Computes sequence-level scores using top-k tokens.

**Core logic:**
```python
# Get top-k tokens at each position
topk_logits, topk_indices = torch.topk(logits, k=topk, dim=-1)

# Ensure actual generated token is in top-k
# (replace lowest top-k if needed)

# Compute log probabilities
topk_log_probs = torch.log_softmax(topk_logits, dim=-1)

# Compute rewards: exp(-|logit_i - logit_label| / T)
logit_diff = topk_logits - label_logits.unsqueeze(-1)
rewards = torch.exp(-torch.abs(logit_diff) / temperature)

# Score: Σ P(i) * reward(i)
per_token_score = (topk_probs * rewards.detach()).sum(dim=-1)
sequence_score = per_token_score.sum(dim=-1)
```

#### `compute_grpo_logits_advantage(sequence_scores, response_mask, index, norm_adv_by_std)`
Computes GRPO-style advantages from sequence scores.

#### `compute_policy_loss_grpo_logits(...)`
Main policy loss function that orchestrates the computation.

### Memory Considerations

- **Top-k reduces memory**: Only consider k tokens per position instead of full vocab
- **Logits returned on-demand**: Only when `loss_mode == "grpo_logits"`
- **Recommended topk values**: 10-20 (trade-off between quality and memory)

### Files Modified

1. **`verl/trainer/ppo/core_algos.py`**:
   - `compute_topk_logits_rewards_and_scores()` - computes top-k rewards
   - `compute_grpo_logits_advantage()` - computes GRPO advantages
   - `@register_policy_loss("grpo_logits")` - registers the loss function

2. **`verl/workers/actor/dp_actor.py`**:
   - Modified `_forward_micro_batch()` to return logits when needed
   - Modified `update_policy()` to pass topk and other parameters

## Why This Design?

### Using Generated Token as Label

Unlike standard SFT where labels come from data, this is **RL**:
- We optimize the **actual trajectories** sampled from the policy
- The "label" is what the model actually generated
- We encourage the model to increase probability of actions that led to good outcomes

### GRPO Normalization

Instead of using raw rewards, we apply group-based normalization:
- Same prompt → multiple samples (group)
- Compare each sample to group average
- More stable than raw reward signals

### Top-K vs Full Vocab

Using top-k is a practical approximation:
- Full vocab: O(vocab_size) memory and computation
- Top-k: O(k) with k << vocab_size
- Most probability mass is in top-k anyway
- Matches original SFT implementation

## Configuration Tuning

### `temperature`
- **Higher** (e.g., 10.0): Slower decay, rewards more uniform
- **Lower** (e.g., 1.0): Faster decay, extreme rewards
- **Recommended**: 5.0 (default)

### `topk`
- **Higher** (e.g., 20): More accurate but slower
- **Lower** (e.g., 5): Faster but may miss important tokens
- **Recommended**: 10 (default)

### `norm_adv_by_std`
- **True**: Normalize by std (original GRPO)
- **False**: Use simple difference (Dr.GRPO style)
- **Recommended**: True (default)
