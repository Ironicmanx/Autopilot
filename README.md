# Flint Autopilot

## Quick Start

1. Create a task file (or use the example):
   ```bash
   cp tasks/example_tasks.txt tasks/my_tasks.txt
   # Edit tasks/my_tasks.txt with your tasks
   ```

2. Preview tasks:
   ```bash
   python3 autopilot.py tasks/my_tasks.txt --dry-run
   ```

3. Run autopilot:
   ```bash
   python3 autopilot.py tasks/my_tasks.txt --workdir /path/to/project
   ```

4. Resume if interrupted:
   ```bash
   python3 autopilot.py tasks/my_tasks.txt --resume
   ```

## Task file format

One task per line; `#` comments and blank lines are skipped.

```text
@read=/proc Inspect processes (read-only)
@allow=/mnt/Games,/tmp Inspect the game files and write a report to /tmp
Summarize the README
```

`@read=...` grants read-only access (file reads/listing; writes and mutating
commands are still refused). `@allow=...` grants read/write access. Both apply
to that task only and merge with the global `--allow-path`. The web UI's
permission slider generates these prefixes automatically. Use the narrowest
paths the task actually needs.

The engine hides its own `logs/`, `results/`, `tasks/`, `autopilot_state.json`
etc. from agent reads/listings/commands; those are operator-facing data. It also
states effective permissions in the task preamble, stops after 3 repeated
permission refusals or 10 consecutive reads with no writes, and records
`status: done | blocked | partial | stalled | failed` in result JSON.

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `lmstudio/recursivesi/flint` | Model to use |
| `--workdir` | `.` | Working directory for tasks |
| `--max-retries` | `2` | Max retries per failed task |
| `--delay` | `5` | Seconds between tasks |
| `--resume` | off | Resume from last completed task |
| `--dry-run` | off | Preview tasks without running |
| `--allow-path DIR` | none | Extra allowed root for all tasks (repeatable) |

## Files

- `tasks/` — Task list files
- `logs/` — Per-task output logs
- `results/` — Per-task JSON results
- `autopilot_state.json` — Progress state (for resume)

## Recommended Flint Settings

For best autopilot results, ensure Flint is loaded with:
- Context: 128K (not 256K — quality degrades)
- KV cache: ON (GPU)
- Temperature: 0.1-0.2 (set in OpenCode agent config)
- Reasoning: disabled via system prompt

## Web Interface

A clean web UI is available for managing tasks and monitoring progress:

```bash
# Start (or it auto-starts on boot via systemd)
systemctl --user start autopilot-web.service

# Access
http://localhost:8888          # Local
http://<your-ip>:8888         # LAN
https://vespera.ddnsgeek.com  # Via reverse proxy (configure on your server)
```

**Authentication:** HTTP Basic Auth. Default: admin/changeme
Change credentials in `web/auth_config.yaml` or via env vars.

**Features:**
- Add/remove tasks via web UI
- Start/stop/pause autopilot
- Real-time progress tracking
- Per-task log viewer
- Results history
- Settings (model, workdir, delay, retries)

**Autostart:** Enabled via systemd user service. Starts on boot (linger enabled).

## Port Configuration

The web interface runs on port **8888**. To expose via vespera.ddnsgeek.com:
1. On your Caddy server, add a reverse proxy:
   ```
   reverse_proxy 192.168.1.226:8888
   ```
2. Or access directly: `http://vespera.ddnsgeek.com:8888`
3. Ensure router port forward for 8888 (if accessing externally)

## Alternative: Aider

If you prefer Aider over OpenCode:
```bash
pip install aider-chat
aider --model openai/lmstudio/recursivesi/flint --openai-api-base http://127.0.0.1:1234/v1 --auto-commits
```

Then feed tasks via: `aider --message "task description"`
