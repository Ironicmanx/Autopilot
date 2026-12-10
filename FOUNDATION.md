# Foundation

Tag: `foundation` (annotated) -> commit `f0e3733` on `lean-autopilot`.

Principle: **flat, directive-based autopilot.** One task file, one agent loop,
four tools, hard stops. No layers, no scout/planner/worker/verifier agents, no
auto-splitting, no recursive orchestration.

## Recovered evidence of the pre-4-layer version

The exact body is **not recoverable**: the OpenCode session rows were pruned,
the workspace snapshots contain no commits, and `~/scripts` never tracked the
autopilot directory. Only this shell-output excerpt survived (from session
`ses_e6db943c3ffe...`, "/ partition filling up"):

```python
#!/usr/bin/env python3
"""
Flint Autopilot — Task Churner (LM Studio API-based agent)

Reads a task list from a file and runs each task through Flint via LM Studio's
OpenAI-compatible API. Implements a tool-calling agent loop for file operations
and command execution.
...
"""
```

Its function index was:

```
TOOLS: write_file, read_file, run_command, list_directory
load_state, save_state, parse_tasks, resolve_path, execute_tool(name, args, workdir),
call_llm(messages, model, lmstudio_url),
run_task(task_text, model, workdir, lmstudio_url, max_iterations=25),
main
```

No lock, budgets, timeouts, context trimming, paging, `replace_in_file`, or
atomic state.

## Where the foundation stands now

`foundation` is the lean branch, which keeps that same flat loop and adds only
later hardening:

- per-call / per-task / per-run timeouts and iteration caps
- one-instance lock, atomic state, resume
- context trimming and chunked `read_file`
- `replace_in_file`
- repeat-call guard and `write_file` overwrite refusal
- honest truncation/empty-answer failure checks

`--no-limits` exists for diagnostics only; it is not a normal operating mode.

## Rules going forward

1. Improve directives and verification before adding engine architecture.
2. One endpoint / one concern per task; no broad audits in a single run.
3. The model owns its final verdict; the engine enforces only mechanical
   limits and damage prevention.
4. Any new layer must first fail as a single flat task, with evidence.
5. Version control from here: commit small changes, tag the good states.
