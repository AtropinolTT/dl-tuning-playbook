# DL Tuning Playbook — Claude Code Skill

A Claude Code skill that encodes Google Research's [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook) ([中文翻译](https://github.com/schrodingercatss/tuning_playbook_zh_cn)) into actionable, structured guidance for diagnosing and optimizing deep neural network training.

## What it does

This skill gives Claude the ability to:

- **Diagnose training failures** — NaN loss, instability, overfitting, slow convergence, high variance, pipeline bottlenecks
- **Guide systematic hyperparameter tuning** — scientific method with target/nuisance/fixed parameter classification, quasi-random search for exploration, Bayesian optimization for exploitation
- **Answer quick-reference questions** — batch size selection, optimizer choice, learning rate schedules, Adam tuning budgets, training step counts

All guidance follows the playbook's core principles: batch size determines speed not quality, learning rate is always a nuisance parameter, inspect training curves before comparing numbers, and fix instability before tuning anything else.

## Installation

```bash
claude skills install dl-tuning-playbook.skill
```

Or copy the `dl-tuning-playbook/` directory into your Claude Code skills folder.

## Usage

The skill triggers automatically when you discuss deep learning training topics. Try:

- "我的Transformer训练的时候loss变成NaN了，lr=0.01，Adam，怎么办？"
- "I have a ResNet-50 at 24% top-1 error, 50 experiments budget — give me a tuning plan"
- "训练loss一直降但validation开始涨，dropout=0.3, weight_decay=1e-4，怎么调？"
- "What's the best learning rate schedule for ImageNet training?"
- "How should I tune Adam's hyperparameters?"

## File structure

```
dl-tuning-playbook/
├── SKILL.md                         # Main entry — self-contained workflows
└── references/
    ├── playbook.md                  # Full Chinese translation (search-only reference)
    ├── diagnosis-flows.md           # Decision trees for 6 failure modes
    └── tuning-workflows.md          # 8 step-by-step tuning protocols
```

## Benchmarks

Evaluated on 3 realistic test cases (Chinese + English) with 19 assertions:

| Configuration | Pass Rate |
|--------------|-----------|
| With skill | **100%** (19/19) |
| Without skill (baseline) | 63.7% (12/19) |

Key differentiators: the skill consistently recommends LR warmup before lowering LR, classifies hyperparameters for fair comparison, insists on re-tuning LR after regularization changes, and uses quasi-random search for exploration.

## Source material

This skill is based on the [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook) by Varun Godbole, George E. Dahl, Justin Gilmer, Christopher J. Shallue, and Zachary Nado (Google Research, Brain Team). The Chinese translation bundled in `references/playbook.md` is from [schrodingercatss/tuning_playbook_zh_cn](https://github.com/schrodingercatss/tuning_playbook_zh_cn).

## License

The playbook content is from Google Research. See the original repository for license details. The skill structure and workflows are CC0 — use freely.
