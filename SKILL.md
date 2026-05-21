---
name: dl-tuning-playbook
description: >
  Systematic deep learning model diagnosis and hyperparameter tuning based on Google's Deep Learning Tuning Playbook.
  Use this skill whenever the user is training or fine-tuning neural networks and needs help with diagnosing training issues
  (loss NaN, instability, overfitting, poor convergence), tuning hyperparameters (learning rate, batch size, optimizer, regularization),
  improving model performance systematically, designing experiments, analyzing training curves, or debugging optimization failures.
  Triggers on phrases like "训练有问题", "调参", "调优", "hyperparameter tuning", "loss NaN", "overfitting",
  "learning rate tuning", "model not converging", "training instability", "how to improve my model",
  "为什么模型不收敛", "过拟合怎么办", "batch size 怎么选", "学习率怎么调",
  and any discussion of deep learning training quality or efficiency.
  Use this skill even if the user does not mention the playbook by name — it encodes expert knowledge about DL tuning methodology.
---

# DL Tuning Playbook

Based on Google Research's Deep Learning Tuning Playbook. Determine the user's need and follow the matching workflow.

## Determine mode

- **Diagnosis**: User reports a training failure (NaN, divergence, overfitting, plateau, slow training) → follow Diagnosis section below
- **Tuning**: User wants to systematically improve a working model → follow Systematic Tuning section below
- **Quick reference**: Narrow factual question → answer from the quick-reference table, optionally search `references/playbook.md`

## Core Principles

These prevent the most common tuning mistakes. Apply them in every response.

1. **Batch size → speed, not quality.** All batch sizes achieve the same final performance when tuned properly. Use the largest your hardware supports. Never tune batch size to fix validation metrics.
2. **LR is always a nuisance parameter.** When comparing any two configs (architectures, regularizers, optimizers), re-tune LR for each independently. Otherwise you're comparing LR quality, not config quality.
3. **Quasi-random search for exploration, Bayesian opt for exploitation.** Halton/Sobol sequences uniformly cover search space, let you change metrics retroactively, and are reproducible. Switch to Bayesian opt only after search space is narrow and well-understood.
4. **Inspect training curves before comparing numbers.** Curves reveal overfitting, instability, compute-bound status, and variance. A single validation number hides everything.
5. **Fix instability before anything else.** If the model can't train stably at the optimal LR, you're capped. Warmup → gradient clipping → architecture check → lower LR (last resort).
6. **One round, one goal.** Change one thing per experiment round. Classify all hyperparameters as target (what you're testing), nuisance (must optimize for fair comparison), or fixed.

For deeper rationale on any principle, search `references/playbook.md`.

## Diagnosis Workflow

When user reports a training problem, first ask for: framework, model architecture, optimizer+LR, batch size, when the problem occurs, and what the training curve looks like.

Then map symptom to the decision tree:

### Loss NaN / Divergence

```
When does NaN appear?
├─ First ~100 steps → Early instability
│   Cause: LR too high for the model+optimizer combo
│   Fix priority:
│   1. LR sweep (constant LR, no decay) to find stable lr*. Sweep 3-4 orders of magnitude log-uniform.
│   2. LR warmup: base_lr ≈ unstable_lr × 10. Scan warmup_steps over [10, 100, 1000, 10000].
│      Post_warmup_steps = warmup_steps × 2. Ensure warmup_steps < 10% of max_train_steps.
│   3. Gradient clipping: record unclipped gradient norms, clip at 90th percentile.
│      If >50% of updates clipped → lower LR instead.
│   4. Architecture: ensure Norm placement is x + Norm(f(x)), not Norm(x + f(x)).
│      Try ReZero init (residual branch initialized to 0).
│   5. Lower LR — last resort. Never accept a suboptimal LR because higher ones diverge.
│
└─ Mid-training (hundreds/thousands of steps in) → Gradient spike
    Cause: outlier batch triggers gradient explosion
    Fix: gradient clipping at 90th percentile of gradient norms
```

### Overfitting (val loss ↑ while train loss ↓)

```
1. Increase existing regularization first:
   - weight_decay: bump by one order of magnitude (e.g., 1e-4 → 1e-3)
   - dropout: 0.3 → 0.5
   Critically: re-tune LR after EACH change.

2. Add new regularizers (cheapest first):
   - Label smoothing (0.05-0.15) — use built-in CrossEntropyLoss(label_smoothing=...)
   - Data augmentation — most impactful if feasible
   - Stochastic Depth / DropPath for deep networks

3. Use retrospective best checkpoint selection — don't stop early.
   Train to completion, pick the checkpoint with lowest val loss.

4. Check LR schedule: StepLR drops can push model into sharp minima.
   Prefer cosine or linear decay.

5. Reduce model capacity — last resort. Exhaust regularization first.

Warning: small LR acts as an implicit regularizer by hindering optimization.
Don't pick a small LR because it doesn't overfit — use a proper LR + explicit regularization.
```

### Loss Plateau / Slow Convergence

```
Training loss barely moves?
├─ From start → LR too small OR model too small OR data/label bug
├─ Mid-training stall → LR decay too aggressive OR saturated (not compute-bound)
└─ Very slow progress → batch size too small → high gradient variance → slow effective progress
    Also check: data augmentation too strong, regularization too heavy
```

### High Step-to-Step Variance

```
Loss oscillates wildly between steps?
Cause: batch size too small → high gradient variance
Fix: increase batch size OR use Polyak averaging (EMA of weights) OR add LR decay
Also check: validation set too small, data not properly shuffled
```

### Training Too Slow (Wall Clock)

```
GPU utilization < 100% → data loading bottleneck
Fix: offline preprocessing, prefetch, more dataloader workers, remove unnecessary features early in pipeline
GPU utilization ~100% → compute bottleneck
Fix: mixed precision, larger batch size, reduce model size
```

## Systematic Tuning Workflow

### Step 1: Establish baseline

Ask: current val metric, config (model/optimizer/LR/batch size/regularization), training curve shape (still improving? saturated? overfitting?), available compute budget for tuning, exploration vs exploitation phase?

### Step 2: Run pre-flight checks

Before any tuning:
- Check training curve: overfitting? instability? still improving? saturated?
- Determine compute-bound status: if training loss still decreasing at final step → compute-bound (training longer helps). If flat → not compute-bound (can use shorter tuning runs).
- Verify batch size: largest that maximizes throughput (samples/sec). Gradient accumulation doesn't count.
- Verify experiment infra: parallel runs, checkpointing, logging, fixed-step evaluation intervals.

### Step 3: Define round goal

One clear, falsifiable question per round. Examples:
- "What's the best weight decay for this model?"
- "Does label smoothing improve validation error?"
- "Is AdamW better than SGD+Momentum for this task?"

### Step 4: Classify hyperparameters

| Type | Definition | Example |
|------|-----------|---------|
| **Target** | What we're testing this round | weight_decay values to compare |
| **Nuisance** | Must be optimized for fair comparison of target values | learning rate (always!) |
| **Fixed** | Proven not to interact with target | model architecture, batch size |

When in doubt, treat as nuisance. Fixing a parameter that interacts with the target produces misleading conclusions.

### Step 5: Design the study

**Exploration phase** (understanding the problem):
- Algorithm: Quasi-random search (Halton/Sobol)
- Search space: wide — best points should NOT hug boundaries
- Trials: allocate across target values AND nuisance optimization
- Training length: short enough to iterate, long enough for signal

**Exploitation phase** (search space well-understood):
- Algorithm: Bayesian optimization
- Search space: narrow, around known best region

### Step 6: Analyze results

1. **Boundary check**: Do best points cluster at any search space edge? → Expand and re-run
2. **Training curves**: Overfitting? Instability? Still improving? Saturated?
3. **Isolation plots**: For each target value, plot best nuisance-optimized result to compare fairly
4. **Variance check**: Run best config 2-3× with different seeds before adopting

### Step 7: Decide

- Is improvement real (beyond training variance)?
- Is it worth the added complexity?
- Yes → adopt as new baseline, plan next round
- No → revert, try different direction

### Compute-Bound Strategy

If training loss still decreasing at end → compute-bound:
- **Round 1** (short runs, ~10% production length): Find good model + optimizer HPs. Warmup and initialization transfer well. LR schedule does NOT transfer — re-tune in round 2.
- **Round 2** (full production length): Take best config from round 1, extend training. For cosine decay: keep base LR, increase max_train_steps. For linear decay: extend constant-LR period.
- Optional round 3: verify conclusions hold at longer training.

### Adam Tuning Budget

| Trials < 10 | Trials 10-25 | Trials 25+ | Trials >> 25 |
|-------------|--------------|------------|--------------|
| LR only | LR + β₁ | LR + β₁ + ε | + β₂ |

Default fixed: β₁=0.9, β₂=0.999, ε=1e-8

## Quick Reference

| Question | Answer |
|----------|--------|
| Default LR schedule? | Cosine or linear decay |
| Best batch size? | Largest your hardware supports (max throughput) |
| How many tuning trials? | ≥20 for meaningful results; more is always better |
| Best optimizer to start? | Most popular for your problem type (AdamW for NLP, SGD+Momentum for CV) |
| Fix NaN loss? | LR warmup → gradient clipping → check architecture → lower LR |
| Fix overfitting? | Increase regularization (re-tune LR after) → label smoothing → data augmentation |
| When Bayesian opt? | Only after search space is narrow and well-sampled |

## Reference Files

- `references/playbook.md` — Full Chinese translation of the Google Tuning Playbook with quick-jump ToC. **Search only — do not read end-to-end.** Use it when the user needs deeper rationale, specific citations, or edge cases not covered above.
- `references/diagnosis-flows.md` — Extended decision trees for all six failure modes. Read only when the compact trees above don't match the user's symptoms.
- `references/tuning-workflows.md` — Detailed step-by-step protocols (initial config, LR sweep, warmup setup, gradient clipping setup, exploration→exploitation transition). Read only when user needs protocol-level detail.
