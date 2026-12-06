# Recursive delegation pilot

**Status:** evaluator implemented; agent trials UNVERIFIED. No training, model calls or paid execution authorized. This is a narrow synthetic diagnostic, not a general agent benchmark.

## Hypothesis

A recursive hierarchy may allocate work better than a single agent or a fixed hierarchy on separable problems, but lose on tightly coupled or trivial problems. The useful result is a conditional routing rule, not a claim that more agents are better. Compare [Fractal](https://github.com/plasma-ai/fractal) (Apache-2.0) with the existing [capability-adaptive harness research](../../ideas/freehand-agent-harness.md). Upstream README explicitly warns that default agent configurations disable approval gates and worktrees are not security boundaries. Do not launch those defaults on a trusted host.

## Offline evaluator

Python 3.10+, standard library only. Freeze Python minor version and this commit for each run (the seeded fixture generator uses Python's random module). No Fractal installation required.

```sh
python experiments/fractal-recursion/pilot.py self-test
python experiments/fractal-recursion/pilot.py emit --kind independent --seed 42 > /tmp/task.json
# In an isolated runner, provide only task.json and ask for answer.json.
python experiments/fractal-recursion/pilot.py score --kind independent --seed 42 --answer /tmp/answer.json
```

The exact integer object is graded by a deterministic oracle; wrong types, extra keys, missing fields and malformed JSON cannot pass. Keep evaluator and held-out seeds outside the agent workspace. Score failed/missing outputs as failures. The fixtures intentionally allow straightforward scripting, so include a deterministic non-LLM baseline; this is a check on orchestration overhead, not an intelligence contest. Self-tests are evaluator tests only.

## Protocol (proposed; not executed)

| Arm | Delegation policy |
| --- | --- |
| Programmatic baseline | Direct deterministic solver; report separately |
| Single agent | One agent, no child spawning |
| Flat | Coordinator and at most two worker agents, no grandchildren |
| Recursive | Coordinator may allocate its two descendant slots at any depth up to two |

Three task families: independent group aggregation, coupled DAG computation, trivial sum. Use seeds 0–4 for setup and 100–119 for held-out evaluation (60 held-out cases per arm); keep scorer and seeds inaccessible during each agent run. Counterbalance arm order by case; run the same model and configuration, clean workspace, prompt and tool permissions. Repeat with separate run IDs when inference is nondeterministic. If the selected backend does not support reproducible sampling, report this. Freeze upstream Fractal commit, agent CLI versions, model identity and hardware before launch. No implicit model downloads or network access; if no compatible local agent backend is installed, mark Fractal integration blocked rather than silently switching to a cloud model.

Initial *proposed* global ceilings per case: 120 seconds elapsed, 8 model calls, 8,000 generated tokens where independently metered, two descendant slots, depth two; count root and descendants together, including retries and synthesis. Compare serial and parallel wall time separately from aggregate CPU/GPU time. No paid API calls unless separately approved. If tokens cannot be reliably metered, omit that meter and use an identical enforceable call and time budget; disclose the limitation. Do not claim Fractal's per-node settings alone enforce aggregate limits. Define how calls are counted for the selected CLI before running.

Run in disposable isolated processes/containers: no credentials, private data, host home, writable host mounts, Docker socket or external network. If using local inference, expose only a dedicated model endpoint inside the isolation boundary. Enforce process/resource ceilings and egress outside the agents; kill the entire process tree at deadline. Supply synthetic fixtures only. No agent writes outside its assigned workspace; export only bounded answer and receipt files. Keep the evaluator, budget ledger and final scoring outside agent control. No automatic pushes, publishing or production dependency.

Record per case: arm, task family, seed, exact model/runner revision, run ID, exact pass, field count, elapsed time, calls, generated tokens (or null), aggregate resource use (or null), child count, maximum depth, failure reason and budget stop. Save raw results including errors. Compare paired exact-pass differences by family, median time and calls per attempted case, and verified successes per aggregate resource unit where metered. Include sample size and paired uncertainty; do not silently drop failures. A ceiling is not a guarantee of quality.

## Decision

Only recommend recursion for a task family if paired results show useful improvement over both agent controls under equivalent enforced ceilings, or comparable quality with lower measured resource use. If direct scripting wins, use it. If results are inconclusive, retain the simpler approach. These tiny fixtures can reject a bad design but cannot establish performance on real research; a second held-out suite of real, source-verifiable research tasks is required before any runtime integration.

Svenbot should remain local-first and dependency-free by default. A future opt-in adapter would require local-compatible model support, explicit workspace scope, external process isolation, global budget and cancellation, and independently verified receipts. No browser companion changes in this pilot.
