#!/usr/bin/env python3
"""
Flint Autopilot Web Interface

A clean, modern web UI for managing and monitoring Flint autopilot tasks.
Runs on port 8888. Accessible via vespera.ddnsgeek.com (configure reverse proxy).

Usage:
    python3 app.py                    # Start on port 8888
    python3 app.py --port 9000        # Custom port
    python3 app.py --host 0.0.0.0     # Bind to all interfaces (default)

Environment:
    AUTOPILOT_DIR  — Path to autopilot directory (default: ~/scripts/autopilot)
"""

import argparse
import base64
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
import uvicorn

# ── Auth ───────────────────────────────────────────────────────────────────
security = HTTPBasic()

AUTH_CONFIG_PATH = None  # Set in main()
_auth_cache = {"user": "admin", "pass": "changeme", "token": "", "loaded": False}


def load_auth_config():
    global _auth_cache
    if _auth_cache["loaded"]:
        return
    # Try env vars first
    env_user = os.environ.get("AUTOPILOT_USER")
    env_pass = os.environ.get("AUTOPILOT_PASS")
    env_token = os.environ.get("AUTOPILOT_TOKEN", "")
    if env_user and env_pass:
        _auth_cache = {"user": env_user, "pass": env_pass, "token": env_token, "loaded": True}
        return
    # Try config file
    cfg_path = AUTH_CONFIG_PATH
    if cfg_path and Path(cfg_path).exists():
        try:
            import yaml
            data = yaml.safe_load(Path(cfg_path).read_text())
            _auth_cache = {
                "user": data.get("username", "admin"),
                "pass": data.get("password", "changeme"),
                "token": data.get("api_token", ""),
                "loaded": True,
            }
            return
        except Exception:
            pass
    # Try simple YAML-like parsing (no pyyaml dependency)
    if cfg_path and Path(cfg_path).exists():
        try:
            data = {}
            for line in Path(cfg_path).read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or ":" not in line:
                    continue
                key, val = line.split(":", 1)
                data[key.strip()] = val.strip()
            _auth_cache = {
                "user": data.get("username", "admin"),
                "pass": data.get("password", "changeme"),
                "token": data.get("api_token", ""),
                "loaded": True,
            }
            return
        except Exception:
            pass
    _auth_cache["loaded"] = True


def verify_credentials(credentials: HTTPBasicCredentials = Depends(security)):
    load_auth_config()
    # Constant-time comparison
    user_ok = secrets.compare_digest(credentials.username, _auth_cache["user"])
    pass_ok = secrets.compare_digest(credentials.password, _auth_cache["pass"])
    if not (user_ok and pass_ok):
        raise HTTPException(
            status_code=401,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


def check_auth(request: Request):
    """Check auth via Basic Auth or Bearer token."""
    load_auth_config()
    # Check Bearer token
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header[7:]
        if _auth_cache["token"] and secrets.compare_digest(token, _auth_cache["token"]):
            return "token"
        raise HTTPException(401, "Invalid token")
    # Check Basic Auth
    if auth_header.startswith("Basic "):
        try:
            decoded = base64.b64decode(auth_header[6:]).decode("utf-8")
            user, passwd = decoded.split(":", 1)
            if secrets.compare_digest(user, _auth_cache["user"]) and \
               secrets.compare_digest(passwd, _auth_cache["pass"]):
                return user
        except Exception:
            pass
    raise HTTPException(
        status_code=401,
        detail="Authentication required",
        headers={"WWW-Authenticate": 'Basic realm="Flint Autopilot"'},
    )

# ── Configuration ──────────────────────────────────────────────────────────
AUTOPILOT_DIR = Path(os.environ.get("AUTOPILOT_DIR", Path.home() / "scripts" / "autopilot"))
TASKS_FILE = AUTOPILOT_DIR / "tasks" / "web_tasks.txt"
STATE_FILE = AUTOPILOT_DIR / "autopilot_state.json"
SETTINGS_FILE = AUTOPILOT_DIR / "web" / "settings.json"
PID_FILE = AUTOPILOT_DIR / "logs" / "autopilot.pid"
LOGS_DIR = AUTOPILOT_DIR / "logs"
RESULTS_DIR = AUTOPILOT_DIR / "results"
AUTOPILOT_SCRIPT = AUTOPILOT_DIR / "autopilot.py"
RUN_LOG = LOGS_DIR / "autopilot_run.log"
STEER_FILE = LOGS_DIR / "steering.jsonl"
DEFAULT_PORT = 8888
DEFAULT_HOST = "0.0.0.0"

DEFAULT_SETTINGS = {
    "workdir": str(Path.home()),
    "model": "recursivesi/flint",
    "delay": 5,
    "max_retries": 2,
    "max_iterations": 25,
    "task_timeout": 1800,
    "run_timeout": 14400,
    "call_timeout": 240,
    "max_call_retries": 1,
}

app = FastAPI(title="Flint Autopilot", version="1.0.0")

# Global state for running process
_runner = {"process": None, "started_at": None, "pid": None, "log_file": None}


# ── Helpers ────────────────────────────────────────────────────────────────

def load_state():
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            return {"completed": [], "failed": [], "current": 0, "started": None}
    return {"completed": [], "failed": [], "current": 0, "started": None}


def load_settings():
    """Load persisted UI settings, falling back to defaults."""
    settings = dict(DEFAULT_SETTINGS)
    if SETTINGS_FILE.exists():
        try:
            data = json.loads(SETTINGS_FILE.read_text())
            if isinstance(data, dict):
                for key in settings:
                    if key in data:
                        settings[key] = data[key]
        except Exception:
            pass
    return settings


def save_settings(settings):
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(settings, indent=2) + "\n")


def pid_is_autopilot(pid):
    """True only if the pid belongs to a live autopilot.py process."""
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
        return "autopilot.py" in cmdline
    except Exception:
        return False


def load_pid():
    """Recover the runner PID after a web-service restart."""
    try:
        pid = int(PID_FILE.read_text().strip())
        return pid if pid_is_autopilot(pid) else None
    except Exception:
        return None


def forget_pid():
    try:
        PID_FILE.unlink()
    except FileNotFoundError:
        pass


def load_tasks():
    """Load tasks from the web tasks file."""
    tasks = []
    if TASKS_FILE.exists():
        task_id = 0
        for line in TASKS_FILE.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            task_id += 1
            tasks.append({"id": task_id, "text": line, "status": "pending"})
    return tasks


def save_tasks(tasks):
    """Save tasks to the web tasks file."""
    lines = ["# Flint Autopilot — Web Task List", "# Generated by web interface", ""]
    for t in tasks:
        lines.append(t["text"])
    TASKS_FILE.write_text("\n".join(lines) + "\n")


def get_task_status(task_id, state):
    """Determine status of a task based on state."""
    completed = state.get("completed", [])
    failed = state.get("failed", [])
    current = state.get("current", 0)
    if task_id in completed:
        return "completed"
    if task_id in failed:
        return "failed"
    if task_id == current and _runner["process"] is not None:
        return "running"
    return "pending"


def get_results():
    """Load all result files."""
    results = {}
    if RESULTS_DIR.exists():
        for f in RESULTS_DIR.glob("task_*.json"):
            try:
                data = json.loads(f.read_text())
                results[data["task_id"]] = data
            except Exception:
                pass
    return results


def is_running():
    """Check if autopilot is running, including across web-service restarts."""
    proc = _runner["process"]
    if proc is not None:
        if proc.poll() is None:
            return True
        _runner["process"] = None
        _runner["pid"] = None
        forget_pid()
    pid = load_pid()
    if pid:
        _runner["pid"] = pid
        return True
    _runner["pid"] = None
    return False


# ── API Endpoints ──────────────────────────────────────────────────────────

@app.get("/api/status")
def api_status(user: str = Depends(check_auth)):
    state = load_state()
    tasks = load_tasks()
    results = get_results()
    running = is_running()

    # Enrich tasks with status
    for t in tasks:
        t["status"] = get_task_status(t["id"], state)
        if t["id"] in results:
            t["result"] = results[t["id"]]

    completed_count = len(state.get("completed", []))
    failed_count = len(state.get("failed", []))
    total = len(tasks)

    return {
        "running": running,
        "started_at": _runner["started_at"],
        "pid": _runner["pid"],
        "state": state,
        "tasks": tasks,
        "total": total,
        "completed": completed_count,
        "failed": failed_count,
        "pending": total - completed_count - failed_count,
        "progress_pct": round((completed_count + failed_count) / total * 100, 1) if total > 0 else 0,
    }


@app.get("/api/tasks")
def api_tasks(user: str = Depends(check_auth)):
    tasks = load_tasks()
    state = load_state()
    results = get_results()
    for t in tasks:
        t["status"] = get_task_status(t["id"], state)
        if t["id"] in results:
            t["result"] = results[t["id"]]
    return {"tasks": tasks}


@app.post("/api/tasks")
def api_add_task(body: dict, user: str = Depends(check_auth)):
    text = body.get("text", "").strip()
    if not text:
        raise HTTPException(400, "Task text is required")
    tasks = load_tasks()
    tasks.append({"id": len(tasks) + 1, "text": text, "status": "pending"})
    # Re-number IDs
    for i, t in enumerate(tasks, 1):
        t["id"] = i
    save_tasks(tasks)
    return {"ok": True, "task": tasks[-1]}


@app.delete("/api/tasks/{task_id}")
def api_delete_task(task_id: int, user: str = Depends(check_auth)):
    tasks = load_tasks()
    if task_id < 1 or task_id > len(tasks):
        raise HTTPException(404, "Task not found")
    tasks.pop(task_id - 1)
    for i, t in enumerate(tasks, 1):
        t["id"] = i
    save_tasks(tasks)
    return {"ok": True}


@app.put("/api/tasks")
def api_update_tasks(body: dict, user: str = Depends(check_auth)):
    """Replace entire task list."""
    new_tasks = body.get("tasks", [])
    tasks = [{"id": i + 1, "text": t.strip(), "status": "pending"} for i, t in enumerate(new_tasks) if t.strip()]
    save_tasks(tasks)
    return {"ok": True, "count": len(tasks)}


@app.get("/api/logs/{task_id}")
def api_logs(task_id: int, user: str = Depends(check_auth)):
    log_path = LOGS_DIR / f"task_{task_id:03d}.log"
    if not log_path.exists():
        return {"log": "", "exists": False}
    content = log_path.read_text()
    # Truncate if too large
    if len(content) > 50000:
        content = content[-50000:]
        content = "...(truncated)...\n" + content
    return {"log": content, "exists": True}


@app.get("/api/results")
def api_results(user: str = Depends(check_auth)):
    return {"results": get_results()}


@app.get("/api/settings")
def api_get_settings(user: str = Depends(check_auth)):
    return {"settings": load_settings()}


@app.post("/api/settings")
def api_set_settings(body: dict, user: str = Depends(check_auth)):
    settings = load_settings()
    for key in DEFAULT_SETTINGS:
        if key not in body:
            continue
        value = body[key]
        if key in ("delay", "max_retries", "max_iterations", "task_timeout",
                   "run_timeout", "call_timeout"):
            try:
                value = int(value)
            except (TypeError, ValueError):
                raise HTTPException(400, f"{key} must be a number")
            if value < 0:
                raise HTTPException(400, f"{key} must be >= 0")
        settings[key] = value
    save_settings(settings)
    return {"ok": True, "settings": settings}


@app.get("/api/run-log")
def api_run_log(user: str = Depends(check_auth)):
    if not RUN_LOG.exists():
        return {"log": "", "exists": False}
    content = RUN_LOG.read_text(errors="replace")
    if len(content) > 30000:
        content = "...(truncated)...\n" + content[-30000:]
    return {"log": content, "exists": True}


EVENT_RE = re.compile(r"^\[(\w+)\]\s?(.*)$")


def parse_session_log(text, limit=300, max_event_chars=6000):
    events = []
    for line in text.splitlines():
        match = EVENT_RE.match(line)
        if match:
            events.append({"kind": match.group(1), "text": match.group(2)})
        elif events:
            events[-1]["text"] += "\n" + line
            if len(events[-1]["text"]) > max_event_chars:
                events[-1]["text"] = events[-1]["text"][:max_event_chars] + "\n…(truncated)"
    return events[-limit:]


@app.get("/api/session")
def api_session(user: str = Depends(check_auth)):
    state = load_state()
    task_id = state.get("in_progress") or state.get("current")
    log_path = None
    if task_id:
        log_path = LOGS_DIR / f"task_{int(task_id):03d}.log"
    if not log_path or not log_path.exists():
        logs = sorted(LOGS_DIR.glob("task_*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        log_path = logs[0] if logs else None
        if log_path:
            try:
                task_id = int(log_path.stem.split("_")[1])
            except (IndexError, ValueError):
                task_id = None
    events = parse_session_log(log_path.read_text(errors="replace")) if log_path else []
    running = is_running()
    last_status = None
    first_write_iteration = None
    if task_id:
        result_path = RESULTS_DIR / f"task_{int(task_id):03d}.json"
        if result_path.exists():
            try:
                result = json.loads(result_path.read_text())
                last_status = result.get("status") or ("done" if result.get("success") else "failed")
                first_write_iteration = (result.get("metrics") or {}).get("first_write_iteration")
            except Exception:
                pass
    stop_reason = next((ev["text"] for ev in reversed(events)
                        if ev["kind"] in ("stop", "nudge", "error")), None)
    return {
        "task_id": task_id,
        "running": running,
        "stale": bool(state.get("in_progress")) and not running,
        "last_status": last_status,
        "first_write_iteration": first_write_iteration,
        "stop_reason": stop_reason,
        "events": events,
        "state": {
            "completed": state.get("completed", []),
            "failed": state.get("failed", []),
            "current": state.get("current"),
            "in_progress": state.get("in_progress"),
        },
    }


@app.post("/api/steer")
def api_steer(body: dict, user: str = Depends(check_auth)):
    message = str(body.get("message") or "").strip()
    if not message:
        raise HTTPException(400, "message required")
    if not is_running():
        raise HTTPException(409, "No active run to steer")
    STEER_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STEER_FILE, "a") as f:
        f.write(json.dumps({"message": message[:2000], "ts": datetime.now().isoformat()}) + "\n")
    return {"ok": True}


@app.post("/api/start")
def api_start(body: dict = {}, user: str = Depends(check_auth)):
    if is_running():
        raise HTTPException(409, "Autopilot is already running")

    # Reset state if requested
    if body.get("reset", False):
        if STATE_FILE.exists():
            STATE_FILE.unlink()
        # Clear old logs/results
        for f in LOGS_DIR.glob("task_*.log"):
            f.unlink()
        for f in RESULTS_DIR.glob("task_*.json"):
            f.unlink()

    settings = load_settings()
    settings.update({k: v for k, v in body.items() if k in DEFAULT_SETTINGS})
    workdir = str(settings["workdir"])
    # Ensure workdir exists
    Path(workdir).expanduser().mkdir(parents=True, exist_ok=True)
    model = str(settings["model"])
    delay = int(settings["delay"])
    max_retries = int(settings["max_retries"])

    # Ensure tasks file exists
    if not TASKS_FILE.exists():
        TASKS_FILE.parent.mkdir(parents=True, exist_ok=True)
        TASKS_FILE.write_text("# Empty task list\n")

    cmd = [
        sys.executable, "-u", str(AUTOPILOT_SCRIPT),
        str(TASKS_FILE),
        "--workdir", workdir,
        "--model", model,
        "--delay", str(delay),
        "--max-retries", str(max_retries),
        "--max-iterations", str(int(settings["max_iterations"])),
        "--task-timeout", str(int(settings["task_timeout"])),
        "--run-timeout", str(int(settings["run_timeout"])),
        "--call-timeout", str(int(settings["call_timeout"])),
        "--max-call-retries", str(int(settings.get("max_call_retries", DEFAULT_SETTINGS["max_call_retries"]))),
        "--steer-file", str(STEER_FILE),
        "--resume",
    ]
    STEER_FILE.parent.mkdir(parents=True, exist_ok=True)
    STEER_FILE.write_text("")

    # Redirect output to a log file instead of a pipe to avoid deadlock
    RUN_LOG.parent.mkdir(parents=True, exist_ok=True)

    try:
        log_f = open(RUN_LOG, "w")
        # Pass OpenCode environment variables
        env = dict(os.environ)
        env.update({
            "OPENCODE": "1",
            "OPENCODE_CLIENT": "cli",
            "OPENCODE_TERMINAL": "1",
            "AI_AGENT": "opencode",
            "TERM": "xterm-256color",
        })
        proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            cwd=str(AUTOPILOT_DIR),
            close_fds=True,
            env=env,
        )
        _runner["process"] = proc
        _runner["started_at"] = datetime.now().isoformat()
        _runner["pid"] = proc.pid
        _runner["log_file"] = str(RUN_LOG)
        # Write PID file so /api/stop can recover the PID across web restarts
        try:
            PID_FILE.parent.mkdir(parents=True, exist_ok=True)
            PID_FILE.write_text(str(proc.pid) + "\n")
        except Exception:
            pass
        return {"ok": True, "pid": proc.pid, "started_at": _runner["started_at"]}
    except Exception as e:
        raise HTTPException(500, f"Failed to start: {e}")


@app.post("/api/stop")
def api_stop(user: str = Depends(check_auth)):
    # Try to recover PID from file if process not currently tracked
    if _runner["process"] is None and _runner["pid"] is None:
        _runner["pid"] = load_pid()
    proc = _runner["process"]
    if proc is None or proc.poll() is not None:
        _runner["process"] = None
        _runner["pid"] = None
        forget_pid()
        return {"ok": True, "message": "Not running"}

    try:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        _runner["process"] = None
        _runner["pid"] = None
        forget_pid()
        return {"ok": True, "message": "Stopped"}
    except Exception as e:
        raise HTTPException(500, f"Failed to stop: {e}")


@app.post("/api/pause")
def api_pause(user: str = Depends(check_auth)):
    # Pause by sending SIGSTOP (Unix)
    proc = _runner["process"]
    if proc is None or proc.poll() is not None:
        raise HTTPException(409, "Not running")
    try:
        import signal
        proc.send_signal(signal.SIGSTOP)
        return {"ok": True, "message": "Paused"}
    except Exception as e:
        raise HTTPException(500, f"Failed to pause: {e}")


@app.post("/api/resume")
def api_resume_proc(user: str = Depends(check_auth)):
    proc = _runner["process"]
    if proc is None or proc.poll() is not None:
        raise HTTPException(409, "Not running")
    try:
        import signal
        proc.send_signal(signal.SIGCONT)
        return {"ok": True, "message": "Resumed"}
    except Exception as e:
        raise HTTPException(500, f"Failed to resume: {e}")


# ── 4-Layer System Endpoints ───────────────────────────────────────────────

# ── Web UI ─────────────────────────────────────────────────────────────────

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Flint Autopilot</title>
<script>document.documentElement.dataset.theme = localStorage.getItem('autopilot-theme') || 'black';</script>
<style>
  :root {
    --bg: #000000;
    --bg2: #0a0a0a;
    --bg3: #161616;
    --border: #2a2a2a;
    --text: #f5f5f5;
    --text2: #a3a3a3;
    --accent: #ffffff;
    --green: #4ade80;
    --red: #f87171;
    --yellow: #fbbf24;
    --purple: #c084fc;
    --cyan: #22d3ee;
  }
  :root[data-theme="classic"] {
    --bg: #0d1117;
    --bg2: #161b22;
    --bg3: #21262d;
    --border: #30363d;
    --text: #c9d1d9;
    --text2: #8b949e;
    --accent: #58a6ff;
    --green: #3fb950;
    --red: #f85149;
    --yellow: #d29922;
    --purple: #bc8cff;
    --cyan: #39d353;
  }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "San Francisco", "Helvetica Neue", Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    line-height: 1.5;
  }
  .icon {
    width: 16px; height: 16px; flex-shrink: 0; vertical-align: -3px;
    fill: none; stroke: currentColor; stroke-width: 2;
    stroke-linecap: round; stroke-linejoin: round;
  }
  h1 .icon, h2 .icon { width: 18px; height: 18px; }
  .container { max-width: 1200px; margin: 0 auto; padding: 20px; }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 16px 0; border-bottom: 1px solid var(--border); margin-bottom: 24px;
  }
  header h1 { font-size: 24px; font-weight: 600; color: var(--text); }
  header .subtitle { color: var(--text2); font-size: 14px; }
  .status-bar {
    display: flex; align-items: center; gap: 16px; flex-wrap: wrap;
    background: var(--bg2); border: 1px solid var(--border); border-radius: 8px;
    padding: 16px; margin-bottom: 24px;
  }
  .status-indicator {
    display: flex; align-items: center; gap: 8px; font-weight: 500;
  }
  .dot { width: 10px; height: 10px; border-radius: 50%; }
  .dot.idle { background: var(--text2); }
  .dot.running { background: var(--green); animation: pulse 1.5s infinite; }
  .dot.stopped { background: var(--red); }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.4; } }
  .stat { text-align: center; }
  .stat .value { font-size: 24px; font-weight: 700; }
  .stat .label { font-size: 12px; color: var(--text2); text-transform: uppercase; }
  .progress-bar {
    width: 100%; height: 8px; background: var(--bg3); border-radius: 4px; overflow: hidden; margin: 12px 0;
  }
  .progress-fill { height: 100%; background: var(--accent); border-radius: 4px; transition: width 0.3s; }
  .controls { display: flex; gap: 8px; flex-wrap: wrap; }
  .btn {
    padding: 8px 16px; border: 1px solid var(--border); border-radius: 6px;
    background: var(--bg3); color: var(--text); cursor: pointer; font-size: 14px;
    transition: all 0.15s;
  }
  .btn:hover { background: var(--bg2); border-color: var(--accent); }
  a.btn { text-decoration: none; display: inline-flex; align-items: center; gap: 4px; }
  .btn.primary { background: var(--text); color: #000; border-color: var(--text); }
  .btn.primary:hover { background: #d4d4d4; }
  .btn.danger { background: #1a0a0a; color: var(--red); border-color: #7f1d1d; }
  .btn.danger:hover { background: #2a0f0f; }
  .btn.success { background: #0a1a0f; color: var(--green); border-color: #14532d; }
  .btn.success:hover { background: #0f2a17; }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }
  @media (max-width: 768px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--bg2); border: 1px solid var(--border); border-radius: 8px; padding: 16px;
  }
  .card h2 { font-size: 16px; margin-bottom: 12px; color: var(--text); }
  .task-list { list-style: none; }
  .task-item {
    display: flex; align-items: flex-start; gap: 12px; padding: 10px 0;
    border-bottom: 1px solid var(--border);
  }
  .task-item:last-child { border-bottom: none; }
  .task-status {
    width: 20px; height: 20px; border-radius: 50%; flex-shrink: 0; margin-top: 2px;
    display: flex; align-items: center; justify-content: center; font-size: 12px;
  }
  .task-status.pending { background: var(--bg3); border: 2px solid var(--text2); }
  .task-status.running { background: var(--yellow); animation: pulse 1.5s infinite; }
  .task-status.completed { background: var(--green); }
  .task-status.failed { background: var(--red); }
  .task-status.completed::after { content: "✓"; color: #fff; font-weight: bold; }
  .task-status.failed::after { content: "✗"; color: #fff; font-weight: bold; }
  .task-text { flex: 1; font-size: 14px; word-break: break-word; }
  .task-actions { display: flex; gap: 4px; }
  .task-actions button {
    background: none; border: none; color: var(--text2); cursor: pointer; padding: 2px 6px;
    font-size: 16px; border-radius: 4px;
  }
  .task-actions button:hover { background: var(--bg3); color: var(--red); }
  .add-task { display: flex; gap: 8px; margin-bottom: 12px; }
  .add-task input, .perm-row input[type="text"] {
    flex: 1; padding: 8px 12px; background: var(--bg3); border: 1px solid var(--border);
    border-radius: 6px; color: var(--text); font-size: 14px;
  }
  .add-task input:focus, .perm-row input[type="text"]:focus { outline: none; border-color: var(--accent); }
  .perm-box { margin-bottom: 10px; padding: 10px; border: 1px solid var(--border); border-radius: 6px; background: var(--bg); }
  .perm-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .perm-row input[type="range"] { width: 110px; accent-color: var(--accent); }
  .perm-label { min-width: 38px; font-size: 12px; color: var(--text2); }
  .perm-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  .perm-chip { display: flex; gap: 6px; align-items: center; padding: 3px 8px; font-size: 12px;
               background: var(--bg3); border: 1px solid var(--border); border-radius: 999px; }
  .perm-chip .read { color: var(--yellow); } .perm-chip .write { color: var(--red); }
  .perm-chip button { padding: 0; border: none; background: none; color: var(--text2); cursor: pointer; }
  .log-viewer {
    background: var(--bg); border: 1px solid var(--border); border-radius: 6px;
    padding: 12px; font-family: 'SF Mono', 'Fira Code', monospace; font-size: 12px;
    max-height: 400px; overflow-y: auto; white-space: pre-wrap; word-break: break-all;
    color: var(--text2);
  }
  .log-viewer:empty::before { content: "Select a task to view its log"; color: var(--text2); }
  .settings { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .settings label { font-size: 13px; color: var(--text2); display: block; margin-bottom: 4px; }
  .settings input, .settings select {
    width: 100%; padding: 6px 8px; background: var(--bg3); border: 1px solid var(--border);
    border-radius: 4px; color: var(--text); font-size: 13px;
  }
  .toast {
    position: fixed; bottom: 20px; right: 20px; padding: 12px 20px; border-radius: 8px;
    background: var(--bg2); border: 1px solid var(--border); color: var(--text);
    opacity: 0; transition: opacity 0.3s; z-index: 1000; font-size: 14px;
  }
  .toast.show { opacity: 1; }
  .toast.success { border-color: var(--green); }
  .toast.error { border-color: var(--red); }
  .empty-state { text-align: center; padding: 32px; color: var(--text2); }
  .task-meta { font-size: 11px; color: var(--text2); margin-top: 4px; }
  .tabs { display: flex; gap: 0; border-bottom: 1px solid var(--border); margin-bottom: 16px; }
  .tab {
    padding: 8px 16px; cursor: pointer; color: var(--text2); border-bottom: 2px solid transparent;
    font-size: 14px;
  }
  .tab.active { color: var(--text); border-bottom-color: var(--text); }
  .tab-content { display: none; }
  .tab-content.active { display: block; }
  .result-card {
    background: var(--bg3); border-radius: 6px; padding: 10px; margin-top: 8px; font-size: 13px;
  }
  .result-card .duration { color: var(--text2); }
  .session-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 8px; }
  .session-title { font-size: 13px; font-weight: 600; }
  .session {
    display: flex; flex-direction: column; gap: 10px; height: 46vh; min-height: 260px;
    overflow-y: auto; padding: 12px; background: #000;
    border: 1px solid var(--border); border-radius: 8px;
  }
  .ev { padding-left: 10px; border-left: 2px solid var(--border); }
  .ev-label { margin-bottom: 3px; font-size: 10px; letter-spacing: .08em; text-transform: uppercase; color: var(--text2); }
  .ev-body {
    margin: 0; white-space: pre-wrap; word-break: break-word;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; line-height: 1.45;
  }
  .ev-user { border-left-color: #fff; }
  .ev-user .ev-body { font-family: inherit; font-size: 13.5px; color: #fff; }
  .ev-assistant { border-left-color: #737373; }
  .ev-tool { border-left-color: var(--yellow); }
  .ev-result { border-left-color: #404040; opacity: .92; }
  .ev-meta { padding-left: 0; border-left-color: transparent; }
  .ev-meta .ev-body { font-size: 11px; color: var(--text2); }
  .ev-error { border-left-color: var(--red); }
  .ev-steer { border-left-color: var(--cyan); }
  .steer-row { display: flex; gap: 8px; margin-top: 10px; }
  .steer-row textarea {
    flex: 1; min-height: 44px; max-height: 140px; resize: vertical; padding: 8px 12px;
    background: var(--bg3); border: 1px solid var(--border); border-radius: 6px;
    color: var(--text); font: inherit; font-size: 13px;
  }
  .steer-row textarea:focus { outline: none; border-color: #fff; }
  .header-left { display: flex; align-items: flex-start; gap: 12px; }
  .theme-toggle { white-space: nowrap; }
  :root[data-theme="classic"] header h1 { color: var(--accent); }
  :root[data-theme="classic"] .btn.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
  :root[data-theme="classic"] .btn.primary:hover { background: #4a90d9; }
  :root[data-theme="classic"] .btn.danger { background: var(--red); color: #fff; border-color: var(--red); }
  :root[data-theme="classic"] .btn.danger:hover { background: #d94540; }
  :root[data-theme="classic"] .btn.success { background: var(--green); color: #fff; border-color: var(--green); }
  :root[data-theme="classic"] .btn.success:hover { background: #35a045; }
  :root[data-theme="classic"] .tab.active { color: var(--accent); border-bottom-color: var(--accent); }
  @media (max-width: 640px) { header { flex-wrap: wrap; gap: 12px; } .header-left { flex-wrap: wrap; } }
  .footer { text-align: center; padding: 24px; color: var(--text2); font-size: 12px; }
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="header-left">
      <button class="btn theme-toggle" id="btnTheme" onclick="toggleTheme()"><svg class="icon" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"></circle><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"></path></svg> Light mode</button>
      <a class="btn theme-toggle" id="btnPanel" href="http://127.0.0.1:8887/" target="_blank" rel="noopener">
        <svg class="icon" viewBox="0 0 24 24"><path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"></path><circle cx="12" cy="12" r="3"></circle></svg>
        Control panel
      </a>
      <div>
        <h1><svg class="icon" viewBox="0 0 24 24"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon></svg> Flint Autopilot</h1>
        <div class="subtitle">Task churner powered by RecursiveSI/flint (39.8B MoE, ~2.5B active)</div>
      </div>
    </div>
    <div class="controls">
      <button class="btn success" id="btnStart" onclick="startAutopilot()"><svg class="icon" viewBox="0 0 24 24"><polygon points="6 3 20 12 6 21 6 3"></polygon></svg> Start</button>
      <button class="btn danger" id="btnStop" onclick="stopAutopilot()" disabled><svg class="icon" viewBox="0 0 24 24"><rect x="5" y="5" width="14" height="14" rx="1"></rect></svg> Stop</button>
      <button class="btn" id="btnPause" onclick="pauseAutopilot()" disabled><svg class="icon" viewBox="0 0 24 24"><rect x="6" y="4" width="4" height="16"></rect><rect x="14" y="4" width="4" height="16"></rect></svg> Pause</button>
    </div>
  </header>

  <div class="status-bar">
    <div class="status-indicator">
      <div class="dot idle" id="statusDot"></div>
      <span id="statusText">Idle</span>
    </div>
    <div class="stat"><div class="value" id="statTotal">0</div><div class="label">Total</div></div>
    <div class="stat"><div class="value" id="statDone" style="color:var(--green)">0</div><div class="label">Done</div></div>
    <div class="stat"><div class="value" id="statFailed" style="color:var(--red)">0</div><div class="label">Failed</div></div>
    <div class="stat"><div class="value" id="statPending" style="color:var(--yellow)">0</div><div class="label">Pending</div></div>
    <div style="flex:1; min-width:200px;">
      <div class="progress-bar"><div class="progress-fill" id="progressFill" style="width:0%"></div></div>
      <div style="font-size:12px;color:var(--text2);text-align:right;" id="progressText">0%</div>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2><svg class="icon" viewBox="0 0 24 24"><line x1="8" y1="6" x2="21" y2="6"></line><line x1="8" y1="12" x2="21" y2="12"></line><line x1="8" y1="18" x2="21" y2="18"></line><line x1="3" y1="6" x2="3.01" y2="6"></line><line x1="3" y1="12" x2="3.01" y2="12"></line><line x1="3" y1="18" x2="3.01" y2="18"></line></svg> Task List</h2>
      <div class="perm-box">
        <div class="perm-row">
          <input type="text" id="permPath" list="permPaths" placeholder="Directory path (e.g. /mnt/Games)"
                 onkeydown="if(event.key==='Enter')addPermission()">
          <datalist id="permPaths">
            <option value="/home/arttu"></option>
            <option value="/tmp"></option>
            <option value="/mnt/Games"></option>
            <option value="/proc"></option>
          </datalist>
          <input type="range" id="permLevel" min="0" max="2" step="1" value="0" oninput="updatePermLabel()">
          <span id="permLevelLabel" class="perm-label">Off</span>
          <button class="btn" onclick="addPermission()">+ Permission</button>
        </div>
        <div id="permChips" class="perm-chips"></div>
      </div>
      <div class="add-task">
        <input type="text" id="newTaskInput" placeholder="Add a new task..." onkeydown="if(event.key==='Enter')addTask()">
        <button class="btn primary" onclick="addTask()">Add</button>
      </div>
      <ul class="task-list" id="taskList">
        <li class="empty-state">No tasks yet. Add one above or load from file.</li>
      </ul>
    </div>

    <div class="card">
      <h2><svg class="icon" viewBox="0 0 24 24"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg> Session</h2>
      <div class="tabs">
        <div class="tab active" onclick="switchTab('session')">Session</div>
        <div class="tab" onclick="switchTab('settings')">Settings</div>
        <div class="tab" onclick="switchTab('results')">Results</div>
        <div class="tab" onclick="switchTab('runlog')">Run Log</div>
      </div>
      <div class="tab-content active" id="tab-session">
        <div class="session-head">
          <span class="session-title" id="sessionTask">No task</span>
          <span class="task-meta" id="sessionMeta"></span>
        </div>
        <div class="session" id="sessionTranscript"></div>
        <div class="steer-row">
          <textarea id="steerInput" placeholder="Steer the running task… (Enter to send, Shift+Enter for newline)"
                    onkeydown="steerKeydown(event)"></textarea>
          <button class="btn primary" id="btnSteer" onclick="sendSteering()" disabled>Send</button>
        </div>
      </div>
      <div class="tab-content" id="tab-settings">
        <div class="settings">
          <div><label>Model</label><input type="text" id="cfgModel" value="recursivesi/flint"></div>
          <div><label>Workdir</label><input type="text" id="cfgWorkdir" value="/home/arttu"></div>
          <div><label>Delay (s)</label><input type="number" id="cfgDelay" value="5" min="0"></div>
          <div><label>Max Retries</label><input type="number" id="cfgRetries" value="2" min="0" max="5"></div>
        </div>
        <div style="margin-top:12px;">
          <button class="btn" onclick="saveSettings()">Save Settings</button>
          <label style="margin-left:12px;font-size:13px;color:var(--text2);">
            <input type="checkbox" id="cfgReset" style="margin-right:4px;"> Reset state on start
          </label>
        </div>
      </div>
      <div class="tab-content" id="tab-runlog">
        <div class="log-viewer" id="runlogViewer"></div>
      </div>
      <div class="tab-content" id="tab-results">
        <div id="resultsView" class="log-viewer"></div>
      </div>
    </div>
  </div>

  <div class="footer">
    Flint Autopilot v1.0 — Powered by RecursiveSI/flint via LM Studio
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
let tasks = [];
let refreshInterval = null;
let sessionInterval = null;

function toast(msg, type='') {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.className = 'toast show ' + type;
  setTimeout(() => t.className = 'toast', 3000);
}

const ICONS = {
  sun: '<svg class="icon" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"></circle><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"></path></svg>',
  moon: '<svg class="icon" viewBox="0 0 24 24"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path></svg>',
  check: '<svg class="icon" viewBox="0 0 24 24"><polyline points="20 6 9 17 4 12"></polyline></svg>',
  x: '<svg class="icon" viewBox="0 0 24 24"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>',
  clock: '<svg class="icon" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"></circle><polyline points="12 6 12 12 16 14"></polyline></svg>',
};
function icon(name) { return ICONS[name] || ''; }

function applyTheme(name) {
  document.documentElement.dataset.theme = name;
  localStorage.setItem('autopilot-theme', name);
  const btn = document.getElementById('btnTheme');
  if (btn) btn.innerHTML = icon(name === 'classic' ? 'moon' : 'sun') + (name === 'classic' ? ' Dark mode' : ' Light mode');
}

function toggleTheme() {
  const current = document.documentElement.dataset.theme === 'classic' ? 'classic' : 'black';
  applyTheme(current === 'black' ? 'classic' : 'black');
}

async function api(path, opts={}) {
  const method = (opts.method || 'GET').toUpperCase();
  let url = path;
  try { url = new URL(path, window.location.href).href; } catch (_) {}
  let res;
  try {
    res = await fetch(path, { headers: {'Content-Type':'application/json'}, ...opts });
  } catch (e) {
    const offline = navigator.onLine === false ? ' (browser offline)' : '';
    throw new Error(`Network error${offline}: ${method} ${url} -> ${e.message}`);
  }
  const text = await res.text();
  let body = null;
  try { body = text ? JSON.parse(text) : null; } catch (_) {}
  if (!res.ok) {
    let detail = body && (body.detail ?? body.error ?? body.message);
    if (Array.isArray(detail)) {
      detail = detail.map(d => `${(d.loc || []).join('.')}: ${d.msg || JSON.stringify(d)}`).join('; ');
    }
    const reason = detail || text.slice(0, 300) || 'Request failed';
    throw new Error(`${method} ${url} -> HTTP ${res.status} ${res.statusText}: ${reason}`);
  }
  return body ?? {};
}

async function refreshStatus() {
  try {
    const data = await api('api/status');
    const running = data.running;
    const dot = document.getElementById('statusDot');
    const text = document.getElementById('statusText');
    if (running) {
      dot.className = 'dot running';
      text.textContent = 'Running';
    } else if (data.completed > 0 || data.failed > 0) {
      dot.className = 'dot idle';
      text.textContent = 'Idle';
    } else {
      dot.className = 'dot idle';
      text.textContent = 'Idle';
    }

    document.getElementById('statTotal').textContent = data.total;
    document.getElementById('statDone').textContent = data.completed;
    document.getElementById('statFailed').textContent = data.failed;
    document.getElementById('statPending').textContent = data.pending;
    document.getElementById('progressFill').style.width = data.progress_pct + '%';
    document.getElementById('progressText').textContent = data.progress_pct + '%';

    // Update buttons
    document.getElementById('btnStart').disabled = running;
    document.getElementById('btnStop').disabled = !running;
    document.getElementById('btnPause').disabled = !running;

    // Update task list
    tasks = data.tasks;
    renderTasks();

    // Keep Run Log live while selected.
    if (document.getElementById('tab-runlog').classList.contains('active')) loadRunLog();
  } catch (e) {
    console.error('Refresh failed:', e);
  }
}

function renderTasks() {
  const list = document.getElementById('taskList');
  if (tasks.length === 0) {
    list.innerHTML = '<li class="empty-state">No tasks yet. Add one above.</li>';
    return;
  }
  list.innerHTML = tasks.map(t => `
    <li class="task-item">
      <div class="task-status ${t.status}"></div>
      <div style="flex:1;">
        <div class="task-text">${escapeHtml(t.text)}</div>
        ${t.result ? `<div class="task-meta">${icon('clock')} ${t.result.duration}s · ${t.result.retries} retries</div>` : ''}
      </div>
      <div class="task-actions">
        <button onclick="deleteTask(${t.id})" title="Delete">${icon('x')}</button>
      </div>
    </li>
  `).join('');
}

function escapeHtml(s) {
  const d = document.createElement('div');
  d.textContent = s;
  return d.innerHTML;
}

let taskPermissions = [];
const PERM_LABELS = ['Off', 'Read', 'Write'];

function updatePermLabel() {
  const level = Number(document.getElementById('permLevel').value);
  document.getElementById('permLevelLabel').textContent = PERM_LABELS[level] || 'Off';
}

function addPermission() {
  const input = document.getElementById('permPath');
  const path = input.value.trim();
  const level = Number(document.getElementById('permLevel').value);
  if (!path) { toast('Directory path required', 'error'); return; }
  if (level === 0) {
    taskPermissions = taskPermissions.filter((p) => p.path !== path);
  } else {
    const existing = taskPermissions.find((p) => p.path === path);
    if (existing) existing.level = level;
    else taskPermissions.push({ path, level });
  }
  input.value = '';
  document.getElementById('permLevel').value = '0';
  updatePermLabel();
  renderPermissions();
}

function removePermission(index) {
  taskPermissions.splice(index, 1);
  renderPermissions();
}

function renderPermissions() {
  document.getElementById('permChips').innerHTML = taskPermissions.map((p, i) => `
    <span class="perm-chip">${escapeHtml(p.path)}
      <span class="${p.level === 2 ? 'write' : 'read'}">${p.level === 2 ? 'write' : 'read'}</span>
      <button onclick="removePermission(${i})" title="Remove">${icon('x')}</button>
    </span>`).join('');
}

function permissionPrefix() {
  const read = taskPermissions.filter((p) => p.level === 1).map((p) => p.path);
  const write = taskPermissions.filter((p) => p.level === 2).map((p) => p.path);
  let prefix = '';
  if (read.length) prefix += '@read=' + read.join(',') + ' ';
  if (write.length) prefix += '@allow=' + write.join(',') + ' ';
  return prefix;
}

async function addTask() {
  const input = document.getElementById('newTaskInput');
  const text = input.value.trim();
  if (!text) return;
  try {
    await api('api/tasks', { method: 'POST', body: JSON.stringify({ text: permissionPrefix() + text }) });
    input.value = '';
    taskPermissions = [];
    renderPermissions();
    toast('Task added', 'success');
    await refreshStatus();
  } catch (e) { toast(e.message, 'error'); }
}

async function deleteTask(id) {
  if (!confirm('Delete this task?')) return;
  try {
    await api('api/tasks/' + id, { method: 'DELETE' });
    toast('Task deleted');
    await refreshStatus();
  } catch (e) { toast(e.message, 'error'); }
}

async function startAutopilot() {
  try {
    const body = {
      workdir: document.getElementById('cfgWorkdir').value,
      model: document.getElementById('cfgModel').value,
      delay: parseInt(document.getElementById('cfgDelay').value) || 5,
      max_retries: parseInt(document.getElementById('cfgRetries').value) || 2,
      reset: document.getElementById('cfgReset').checked,
    };
    const data = await api('api/start', { method: 'POST', body: JSON.stringify(body) });
    toast('Autopilot started (PID ' + data.pid + ')', 'success');
    await refreshStatus();
  } catch (e) { toast(e.message, 'error'); }
}

async function stopAutopilot() {
  try {
    await api('api/stop', { method: 'POST' });
    toast('Autopilot stopped');
    await refreshStatus();
  } catch (e) { toast(e.message, 'error'); }
}

async function pauseAutopilot() {
  try {
    await api('api/pause', { method: 'POST' });
    toast('Autopilot paused');
  } catch (e) { toast(e.message, 'error'); }
}


function eventClass(kind) {
  return { directive: 'user', assistant: 'assistant', tool: 'tool', result: 'result',
           steer: 'steer', error: 'error' }[kind] || 'meta';
}
function eventLabel(kind) {
  return { directive: 'Task', assistant: 'Assistant', tool: 'Tool call', result: 'Tool output',
           steer: 'Steering', error: 'Error', llm: 'Model', call: 'Request', stop: 'Stop',
           retry: 'Retry' }[kind] || kind;
}
function renderSession(data) {
  const box = document.getElementById('sessionTranscript');
  const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
  box.textContent = '';
  if (!data.events.length) {
    const empty = document.createElement('div');
    empty.className = 'empty-state';
    empty.textContent = 'No session activity yet. Add a task and press Start.';
    box.appendChild(empty);
  }
  for (const ev of data.events) {
    const wrap = document.createElement('div');
    wrap.className = 'ev ev-' + eventClass(ev.kind);
    const label = document.createElement('div');
    label.className = 'ev-label';
    label.textContent = eventLabel(ev.kind);
    const body = document.createElement('pre');
    body.className = 'ev-body';
    body.textContent = ev.text;
    wrap.appendChild(label); wrap.appendChild(body); box.appendChild(wrap);
  }
  document.getElementById('sessionTask').textContent = data.task_id ? 'Task ' + data.task_id : 'No task';
  const bits = [data.running ? 'running' : 'idle'];
  if (data.last_status) bits.push('status: ' + data.last_status);
  if (data.first_write_iteration) bits.push('first write iter ' + data.first_write_iteration);
  if (data.stale) bits.push('stale in_progress');
  if (data.state && data.state.in_progress) bits.push('in progress ' + data.state.in_progress);
  if (data.stop_reason) bits.push(data.stop_reason.slice(0, 100));
  document.getElementById('sessionMeta').textContent = bits.join(' · ');
  document.getElementById('btnSteer').disabled = !data.running;
  if (nearBottom) box.scrollTop = box.scrollHeight;
}
async function refreshSession() {
  try { renderSession(await api('api/session')); }
  catch (e) { document.getElementById('sessionMeta').textContent = 'session error: ' + e.message; }
}
function steerKeydown(e) {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendSteering(); }
}
async function sendSteering() {
  const input = document.getElementById('steerInput');
  const message = input.value.trim();
  if (!message) return;
  try {
    await api('api/steer', { method: 'POST', body: JSON.stringify({ message }) });
    input.value = '';
    toast('Steering sent', 'success');
  } catch (e) { toast(e.message, 'error'); }
}

function switchTab(name) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  event.target.classList.add('active');
  document.getElementById('tab-' + name).classList.add('active');
  if (name === 'results') loadResults();
  if (name === 'runlog') loadRunLog();
  if (name === 'session') refreshSession();
}

async function loadRunLog() {
  try {
    const data = await api('api/run-log');
    document.getElementById('runlogViewer').textContent = data.log || '(no run log yet)';
  } catch (e) {
    document.getElementById('runlogViewer').textContent = 'Error: ' + e.message;
  }
}

async function loadResults() {
  try {
    const data = await api('api/results');
    const results = Object.values(data.results);
    const view = document.getElementById('resultsView');
    if (results.length === 0) {
      view.textContent = 'No results yet.';
      return;
    }
    view.innerHTML = results.map(r => `
      <div class="result-card">
        <strong>Task ${r.task_id}</strong>: ${escapeHtml(r.task.substring(0,80))}${r.task.length>80?'...':''}
        <br><span class="${r.success ? 'status completed' : 'status failed'}" style="display:inline-block;width:12px;height:12px;margin-right:4px;"></span>
        ${r.success ? icon('check') + ' Success' : icon('x') + ' Failed'} · <span class="duration">${r.duration}s</span> · ${r.retries} retries
        ${r.status ? ' · ' + escapeHtml(r.status) : ''}
        ${(r.metrics && r.metrics.first_write_iteration) ? ' · first write iter ' + r.metrics.first_write_iteration : ''}
        <br><span style="color:var(--text2);font-size:11px;">${r.timestamp}</span>
      </div>
    `).join('');
  } catch (e) {
    document.getElementById('resultsView').textContent = 'Error: ' + e.message;
  }
}

async function saveSettings() {
  try {
    const body = {
      workdir: document.getElementById('cfgWorkdir').value,
      model: document.getElementById('cfgModel').value,
      delay: parseInt(document.getElementById('cfgDelay').value) || 5,
      max_retries: parseInt(document.getElementById('cfgRetries').value) || 2,
    };
    await api('api/settings', { method: 'POST', body: JSON.stringify(body) });
    toast('Settings saved', 'success');
  } catch (e) { toast(e.message, 'error'); }
}

// Load settings on page load
async function loadSettingsOnStartup() {
  try {
    const data = await api('api/settings');
    const s = data.settings;
    if (s) {
      document.getElementById('cfgModel').value = s.model || 'recursivesi/flint';
      document.getElementById('cfgWorkdir').value = s.workdir || '/home/arttu';
      document.getElementById('cfgDelay').value = s.delay || 5;
      document.getElementById('cfgRetries').value = s.max_retries || 2;
    }
  } catch (e) {
    console.error('Failed to load settings:', e);
  }
}

// Auto-refresh
applyTheme(document.documentElement.dataset.theme || 'black');
refreshStatus();
refreshInterval = setInterval(refreshStatus, 3000);
refreshSession();
sessionInterval = setInterval(refreshSession, 2000);
loadSettingsOnStartup();
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def index(user: str = Depends(check_auth)):
    return HTML_TEMPLATE


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    global AUTOPILOT_DIR, TASKS_FILE, STATE_FILE, LOGS_DIR, RESULTS_DIR, AUTOPILOT_SCRIPT

    parser = argparse.ArgumentParser(description="Flint Autopilot Web Interface")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--autopilot-dir", default=str(AUTOPILOT_DIR))
    args = parser.parse_args()

    global AUTH_CONFIG_PATH
    AUTOPILOT_DIR = Path(args.autopilot_dir)
    AUTH_CONFIG_PATH = AUTOPILOT_DIR / "web" / "auth_config.yaml"
    TASKS_FILE = AUTOPILOT_DIR / "tasks" / "web_tasks.txt"
    STATE_FILE = AUTOPILOT_DIR / "autopilot_state.json"
    LOGS_DIR = AUTOPILOT_DIR / "logs"
    RESULTS_DIR = AUTOPILOT_DIR / "results"
    AUTOPILOT_SCRIPT = AUTOPILOT_DIR / "autopilot.py"

    # Ensure dirs exist
    TASKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not TASKS_FILE.exists():
        TASKS_FILE.write_text("# Flint Autopilot — Web Task List\n")

    print(f"⚡ Flint Autopilot Web Interface")
    print(f"   Listening on: http://{args.host}:{args.port}")
    print(f"   Autopilot dir: {AUTOPILOT_DIR}")
    print(f"   Tasks file: {TASKS_FILE}")
    print()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
