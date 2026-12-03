# Idea: capability-adaptive agent harnesses

- **Status:** exploring (no lab measurements)
- **Constraint:** matched model, environment, budget and task verifier
- **Sources:** [Freehand v1, Dec 1 2026](https://arxiv.org/abs/2612.02442v1), [full text](https://arxiv.org/html/2612.02442v1), [upstream implementation](https://github.com/microsoft/FreeHand).
- **Transfer experiment:** [Svenbot harness research branch](https://github.com/Svyable/svenbot/tree/research/freehand-harness).

## Hypothesis

A capable model may solve tasks more effectively when it chooses strategy, action granularity, command duration and working-context retention rather than following fixed prescriptions. The paper reports positive results for frontier models and a reversal for smaller models. Neither result is a Frontier Lab measurement.

## Minimal test

1. Prompt-only ablation: reuse Svenbot's synthetic browser tasks and unchanged verifier; compare structured vs descriptive prompts on the same already-installed model, counterbalance order, repeat across model capacities.
2. In a disposable, network-denied container with synthetic files and no credentials, compare a baseline agent, descriptive prompt + generic execution, model-chosen command duration under host ceilings, and model-managed *working* context with immutable instructions and audit ledger. Add each mechanism separately, then combined. Record the exact source/runner revision and environment. Do not copy upstream code before license verification.
3. Provide observed context occupancy, token counts, elapsed time and remaining hard budget; record unavailable meters as unknown. Test identical verifier, paired tasks and seeds, equal total budget, independent held-out tasks, and repeated runs. Include failures, timeout and invalid action rates. Report paired differences, uncertainty, actual costs or local resource measurements, not proxies masquerading as tokens.

## Risks / measurement traps

A shell is not a sandbox. Enforce permissions, network denial, resource caps and immutable logs outside model control; never mount personal files or secrets. The editable context is not the authority layer or audit record. Do not conflate shorter prompts with the full Freehand architecture, or exact quote checks with semantic task success. Never infer small model competence from parameter count. No cloud spend, downloads or production deployment authorized by this idea.

## Next step

Run the Svenbot prompt-only pilot on explicitly installed small and stronger models, then evaluate bounded general execution on disposable lab fixtures. Retain the existing harness if quality or safety regressions outweigh measured gains.
