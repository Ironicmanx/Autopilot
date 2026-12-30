#!/usr/bin/env python3
"""
Flint Autopilot — Task Churner (LM Studio API-based agent)

Reads a task list and runs each task through Flint via LM Studio's
OpenAI-compatible API. Implements a tool-calling agent loop for file operations
and command execution.

Hardened for unattended runs:
  - bounded LLM calls with bounded retry (one slow call cannot kill a run)
  - per-task and per-run wall-clock budgets
  - incremental per-task logs and atomic state writes
  - tool guardrails (no sudo, no GUI launches, process-group kill on timeout)

Usage:
    python3 autopilot.py [tasks_file] [options]

Task file format (tasks.txt):
    # Lines starting with # are comments
    # Blank lines are skipped
    # Each task is a single line
    # Optional per-task permission prefixes:
    #   @read=/proc Inspect processes (read-only)
    #   @allow=/mnt/Games,/tmp Inspect and write there

Options:
    --model MODEL           Model to use (default: recursivesi/flint)
    --workdir DIR           Working directory for tasks (default: current)
    --max-retries N         Max retries per task (default: 2)
    --delay SECS            Delay between tasks (default: 5)
    --resume                Skip completed tasks, continue partial ones
    --dry-run               Print tasks without running them
    --max-iterations N      Max agent iterations per task (default: 25)
    --lmstudio-url URL      LM Studio API URL (default: http://127.0.0.1:1234)
    --call-timeout SECS     Per LLM call socket timeout (default: 180)
    --max-call-retries N    Retries per LLM call (default: 2)
    --task-timeout SECS     Max wall clock per task (default: 1800)
    --run-timeout SECS      Max wall clock for whole run (default: 14400)
    --command-timeout SECS  Max wall clock per shell command (default: 120)
"""

import argparse
import fcntl
import itertools
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────────────────
DEFAULT_MODEL = "recursivesi/flint"
DEFAULT_TASKS_FILE = "tasks.txt"
DEFAULT_WORKDIR = "."
DEFAULT_MAX_RETRIES = 2
DEFAULT_DELAY = 5
DEFAULT_MAX_ITERATIONS = 25
DEFAULT_LMSTUDIO_URL = "http://127.0.0.1:1234"
DEFAULT_CALL_TIMEOUT = 240
DEFAULT_MAX_CALL_RETRIES = 1
DEFAULT_TASK_TIMEOUT = 1800      # 30 min per task
DEFAULT_RUN_TIMEOUT = 14400      # 4 h per run (never days)
DEFAULT_COMMAND_TIMEOUT = 120
MAX_RESULT_CHARS = 10000
MAX_PRIOR_LOG_CHARS = 3000
# Keep accumulated conversation payload bounded so long tasks don't blow up
# context, per-call latency, or reasoning overhead. We never drop messages
# (that would break tool_call/tool pairing); we truncate OLD contents only,
# always keeping recent messages intact.
MAX_CONTEXT_CHARS = 48000
KEEP_RECENT_MESSAGES = 4
TRIMMED_CONTENT_CHARS = 500

# ── Paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent.resolve()
LOGS_DIR = SCRIPT_DIR / "logs"
RESULTS_DIR = SCRIPT_DIR / "results"
STATE_FILE = SCRIPT_DIR / "autopilot_state.json"
LOCK_FILE = SCRIPT_DIR / "autopilot.lock"

_lock_handle = None

# ── Tool Definitions ───────────────────────────────────────────────────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file. Creates parent directories if needed. Overwrites existing files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path (relative to workdir or absolute)"},
                    "content": {"type": "string", "description": "Content to write to the file"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file. Long files are returned in chunks; "
                           "pass offset_chars and/or max_chars to read further chunks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read"},
                    "offset_chars": {"type": "integer", "description": "Skip this many characters from the start (for chunked reading)"},
                    "max_chars": {"type": "integer", "description": "Maximum characters to return (default 10000)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "replace_in_file",
            "description": "Make a minimal edit to an existing file inside workdir. Replaces old_text with new_text "
                           "only when old_text occurs exactly once. Prefer this over write_file for large existing files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path (relative to workdir or absolute inside workdir)"},
                    "old_text": {"type": "string", "description": "Exact existing text to replace; must occur exactly once"},
                    "new_text": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a shell command and return its output. Use for running tests, checking files, etc. Do not launch GUI apps or use sudo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List files and directories in a path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path to list (default: workdir)"},
                },
                "required": [],
            },
        },
    },
]

SYSTEM_PROMPT = """You are an expert coding agent. You complete the user's directive by writing code, running commands, and verifying your work.

IMPORTANT: Do NOT use chain-of-thought reasoning. Respond directly with tool calls or final answers. No <think> blocks.

Rules:
- Work ONLY on the given directive. Do NOT invent extra tasks (tests, docs, refactoring, cleanup, extra features) unless the directive explicitly asks for them.
- Do NOT launch GUI applications or interactive programs. Verify with non-blocking checks (pgrep, systemctl, file checks) instead.
- Do NOT use sudo or take root-only/destructive actions. If those are required, write a script for the user and say so.
- Stay inside the working directory. Never modify other projects or system files.
- Use replace_in_file for minimal edits to existing files; use write_file only for new files. Use run_command to test. Always verify your work.
- Be thorough but efficient. Before finishing, verify with tools (read back changed files, run the check). Then report DONE with evidence, or NOT DONE with the blocker.
- Verify once: after a service is enabled/started and one status check succeeds, stop checking and finish. Never repeat the same check.
- Do not ask questions. Make reasonable decisions and proceed. Keep responses concise.
"""

# Commands that open a GUI or need a password. Block them *before* execution:
# a GUI launch inside the loop blocks forever, and sudo has no passwordless setup.
GUI_LAUNCH_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:nohup\s+|setsid\s+)?"
    r"(?:flatpak\s+run\s+[^;&|]*?\b)?"
    r"(?:lutris|steam|wine64|wine|firefox|chromium-browser|chromium|google-chrome|"
    r"code|gedit|kate|nautilus|dolphin|xterm|konsole|gparted|virt-manager|mpv|vlc)\b",
    re.IGNORECASE,
)
OPEN_RE = re.compile(r"\b(?:xdg-open|gio\s+open|kde-open|gnome-open)\b", re.IGNORECASE)
SUDO_RE = re.compile(r"\bsudo\b", re.IGNORECASE)
PROTECTED_DIRS = ("/etc", "/usr", "/bin", "/sbin", "/boot", "/proc", "/sys", "/dev")


# ── State ──────────────────────────────────────────────────────────────────

def load_state():
    default = {"completed": [], "failed": [], "current": 0, "started": None, "in_progress": None}
    if STATE_FILE.exists():
        try:
            state = json.loads(STATE_FILE.read_text())
            if isinstance(state, dict):
                for key, value in default.items():
                    state.setdefault(key, value)
                return state
        except Exception:
            pass
    return default


def save_state(state):
    """Atomic write: a crash mid-write cannot corrupt progress."""
    tmp = STATE_FILE.with_name(STATE_FILE.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    os.replace(tmp, STATE_FILE)


def acquire_lock():
    """Keep two autopilots from corrupting shared state."""
    global _lock_handle
    _lock_handle = open(LOCK_FILE, "w")
    try:
        fcntl.flock(_lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        _lock_handle.close()
        _lock_handle = None
        return False
    _lock_handle.write(str(os.getpid()))
    _lock_handle.flush()
    return True


TASK_PREFIX_RE = re.compile(r"^@(allow|read)=([^\s]+)\s+(.+)$")


def parse_tasks(filepath):
    """Return (task_id, text, allowed_paths, readonly_paths) per line.

    Optional per-task permission prefixes, repeatable, before the text:
        @read=/path/one,/path/two   read-only access
        @allow=/path/three         read/write access
    """
    tasks = []
    task_id = 0
    with open(filepath) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            task_id += 1
            allowed, readonly = [], []
            while True:
                match = TASK_PREFIX_RE.match(line)
                if not match:
                    break
                kind, paths, line = match.group(1), match.group(2), match.group(3).strip()
                target = allowed if kind == "allow" else readonly
                target.extend(p for p in paths.split(",") if p)
            if not line:
                print(f"Warning: task {task_id} line {lineno} has permissions but no task text; skipping",
                      file=sys.stderr)
                task_id -= 1
                continue
            tasks.append((task_id, line, allowed, readonly))
    return tasks


def resolve_path(path, workdir):
    p = Path(path).expanduser()
    return p if p.is_absolute() else Path(workdir) / p


def is_protected(path):
    resolved = str(Path(path).resolve())
    return any(resolved == d or resolved.startswith(d + "/") for d in PROTECTED_DIRS)


def allowed_roots(workdir, extra_roots=()):
    roots = [Path(workdir).expanduser().resolve()]
    for root in extra_roots or ():
        try:
            roots.append(Path(root).expanduser().resolve())
        except OSError:
            pass
    return roots


# Autopilot's own runtime files must never enter the agent's context; they are
# operator-facing state, not part of the task.
ARTIFACT_NAMES = {
    "autopilot.lock", "autopilot_state.json", "autopilot_state.json.tmp",
    "autopilot_run.log", "steering.jsonl",
}
ARTIFACT_DIRS = {"logs", "results", "tasks", "web", "__pycache__", ".git"}


def is_agent_artifact(path, workdir):
    """True for autopilot's own state/logs/results/tasks, when they live beside workdir."""
    try:
        p = Path(path).expanduser().resolve(strict=False)
    except OSError:
        return False
    # Only hide artifacts from the autopilot install dir, not a git repo the task targets.
    ap_dir = Path(__file__).parent.resolve()
    if not _is_under(p, ap_dir):
        return False
    rel = p.relative_to(ap_dir)
    if any(part in ARTIFACT_DIRS for part in rel.parts[:-1]):
        return True
    return rel.name in ARTIFACT_NAMES or rel.name.startswith("task_") and rel.name.endswith(".log")


def allowed_summary(workdir, extra_roots=(), read_roots=()):
    roots = [str(r) for r in allowed_roots(workdir, extra_roots)]
    read_only = [str(r) for r in read_roots]
    return f"workdir/allowed write roots: {', '.join(roots)}; read-only roots: {', '.join(read_only) or 'none'}"


def filter_artifacts_from_command(command, workdir):
    """Neutralize shell commands whose purpose is to read autopilot's own artifacts."""
    ap_dir = Path(__file__).parent.resolve()
    patterns = [str(ap_dir / name) for name in ARTIFACT_DIRS | ARTIFACT_NAMES]
    patterns += ["autopilot_state.json", "autopilot_run.log", "task_*.log", "results/task_*.json"]
    if not any(p in command for p in ("autopilot", "logs/", "results/", "task_")):
        return command
    for token in re.findall(r"[^\s'\";|&<>()]+", command):
        if "*" in token and not any(wild in token for wild in ("task_*.log", "task_*.json")):
            continue
        if is_agent_artifact(token, workdir):
            return None
    if re.search(r"\b(?:cat|head|tail|grep|less|ls)\b.*(?:autopilot_state|autopilot_run|task_\d+\.log|results/task_)", command):
        return None
    return command


BROAD_SCAN_RE = re.compile(r"\b(?:grep\s+-[A-Za-z]*r[A-Za-z]*|rg|find)\b", re.IGNORECASE)


def broad_scan_violation(command, workdir, extra_roots=(), read_roots=()):
    """Reject broad recursive scans spanning roots outside the allowed paths.

    Explicit @read=/ (or --allow-path /) intentionally permits whole-disk scans.
    """
    if "/" in read_roots or "/" in extra_roots:
        return None
    if not BROAD_SCAN_RE.search(command):
        return None
    roots = allowed_roots(workdir, list(extra_roots) + list(read_roots))
    for raw in re.findall(r"[^\s'\";|&<>()]+", command):
        token = raw.split("=", 1)[-1] if raw.startswith("-") and "=" in raw else raw
        token = token.rstrip(".,:)]}")
        if not token.startswith(("/", "~")):
            continue
        if token in ("/dev/null", "/proc/self"):
            continue
        try:
            resolved = Path(token).expanduser().resolve(strict=False)
        except OSError:
            continue
        if not any(_is_under(resolved, root) for root in roots):
            return token
    return None


def resolve_confined(path, workdir, extra_roots=()):
    """Resolve a path and require it to stay inside workdir or an allowed root."""
    candidate = resolve_path(path, workdir).expanduser()
    try:
        resolved = candidate.resolve(strict=False)
    except OSError:
        resolved = candidate.absolute()
    for root in allowed_roots(workdir, extra_roots):
        try:
            resolved.relative_to(root)
            return resolved, None
        except ValueError:
            continue
    return resolved, (f"Error: Refusing to access path outside allowed roots: {path} "
                      f"({allowed_summary(workdir, extra_roots)})")


MUTATING_COMMAND_RE = re.compile(
    r"\b(?:rm|mv|cp|dd|tee|truncate|chmod|chown|chgrp|ln|mkdir|rmdir|touch|kill|pkill|shred)\b"
    r"|\bsed\s+-i|\bperl\s+-i|\bfind\b.*(?:-delete|-exec)|\bgit\s+(?:clean|reset|checkout|restore)\b",
    re.IGNORECASE,
)
REDIRECT_RE = re.compile(r"(?:\d?>>?)\s*([^\s;&|]+)")
SAFE_REDIRECT_TARGETS = {"/dev/null"}


def command_path_violation(command, workdir, extra_roots=()):
    """Best-effort: reject obviously mutating shell commands aimed outside workdir.

    Not a security boundary (shell can bypass this via variables, interpreters,
    etc.); it prevents the common accidental cross-project/system write.
    Read-only commands with stderr redirects (2>/dev/null, 2>&1) are not blocked.
    """
    mutating = bool(MUTATING_COMMAND_RE.search(command))
    redirect_targets = REDIRECT_RE.findall(command)
    if not mutating and not redirect_targets:
        return None

    if mutating:
        # Check every path-looking argument of a mutating command.
        candidates = re.findall(r"[^\s'\";|&<>()]+", command)
    else:
        # Only the redirect destination can be mutated by an otherwise read-only command.
        candidates = redirect_targets

    roots = allowed_roots(workdir, extra_roots)
    for raw in candidates:
        token = raw.split("=", 1)[-1] if raw.startswith("-") and "=" in raw else raw
        token = token.rstrip(".,:)]}")
        if not token or token in ("/", ".", "..", "-") or token in SAFE_REDIRECT_TARGETS:
            continue
        looks_path = token.startswith(("/", "~", "./", "../")) or "/.." in token or token.startswith("..")
        if not looks_path:
            continue
        try:
            candidate = Path(token).expanduser()
            if not candidate.is_absolute():
                candidate = Path(workdir) / candidate
            resolved = candidate.resolve(strict=False)
        except OSError:
            continue
        if not any(_is_under(resolved, root) for root in roots):
            return token
    return None


def _is_under(path, root):
    try:
        Path(path).relative_to(root)
        return True
    except ValueError:
        return False


def replace_in_file(path, old_text, new_text, workdir, extra_roots=()):
    """Replace one unique occurrence in an existing workdir file, atomically."""
    if not isinstance(old_text, str) or not isinstance(new_text, str):
        return "Error: old_text and new_text must be strings"
    if not old_text:
        return "Error: old_text must not be empty"
    if old_text == new_text:
        return "Error: old_text and new_text are identical"

    target_unresolved = resolve_path(path, workdir).expanduser()
    target, confined_error = resolve_confined(path, workdir, extra_roots)
    if confined_error:
        return confined_error
    if is_protected(target):
        return f"Error: Refusing to write to protected system path: {target}"
    if not target.exists():
        return f"Error: File not found: {target}"
    if not target.is_file():
        return f"Error: Not a regular file: {target}"
    if target_unresolved.is_symlink():
        return f"Error: Refusing to edit symlink: {target_unresolved}"

    try:
        original = target.read_text()
    except Exception as e:
        return f"Error: {e}"

    occurrences = original.count(old_text)
    if occurrences != 1:
        return f"Error: old_text occurs {occurrences} times; expected exactly 1"

    replacement = original.replace(old_text, new_text, 1)
    tmp_name = None
    try:
        import tempfile
        fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
        with os.fdopen(fd, "w") as f:
            f.write(replacement)
        os.replace(tmp_name, target)
        tmp_name = None
        return f"File edited successfully: {target}"
    except Exception as e:
        return f"Error: {e}"
    finally:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


# ── Tools ──────────────────────────────────────────────────────────────────

def execute_tool(name, args, workdir, command_timeout=DEFAULT_COMMAND_TIMEOUT, extra_roots=(), read_roots=()):
    """Execute a tool call and return the result string."""
    try:
        if name == "write_file":
            if is_agent_artifact(args["path"], workdir):
                return "Error: Refusing to write to autopilot's own state/logs/results (operator-only data)"
            path, confined_error = resolve_confined(args["path"], workdir, extra_roots)
            if confined_error:
                return confined_error
            if is_protected(path):
                return f"Error: Refusing to write to protected system path: {path}"
            if path.is_symlink():
                return f"Error: Refusing to write through symlink: {path}"
            if path.exists() and path.is_file():
                try:
                    existing = path.read_text(errors="ignore")
                except Exception:
                    existing = ""
                if existing.strip():
                    return (f"Error: Refusing to overwrite existing non-empty file: {path}. "
                            "Use replace_in_file for edits, or delete it first if a rewrite is intended.")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(args["content"])
            return f"File written successfully: {path} ({len(args['content'])} bytes)"

        elif name == "read_file":
            if is_agent_artifact(args["path"], workdir):
                return "Error: Refusing to read autopilot's own state/logs/results (operator-only data)"
            path, confined_error = resolve_confined(args["path"], workdir, list(extra_roots) + list(read_roots))
            if confined_error:
                return confined_error
            if not path.exists():
                return f"Error: File not found: {path}"
            content = path.read_text()
            try:
                offset_chars = max(0, int(args.get("offset_chars") or 0))
            except (TypeError, ValueError):
                offset_chars = 0
            try:
                max_chars = int(args.get("max_chars") or MAX_RESULT_CHARS)
            except (TypeError, ValueError):
                max_chars = MAX_RESULT_CHARS
            if max_chars <= 0:
                max_chars = MAX_RESULT_CHARS
            if offset_chars:
                content = content[offset_chars:]
            total_after_offset = len(content)
            if len(content) > max_chars:
                remaining = total_after_offset - max_chars
                content = content[:max_chars] + (
                    f"\n...(truncated, {remaining} chars remain; "
                    f"call read_file again with offset_chars={offset_chars + max_chars})..."
                )
            return content

        elif name == "replace_in_file":
            return replace_in_file(
                args["path"],
                args.get("old_text", ""),
                args.get("new_text", ""),
                workdir,
                extra_roots,
            )

        elif name == "run_command":
            cmd = args["command"]
            if filter_artifacts_from_command(cmd, workdir) is None:
                return "Error: Refusing to inspect autopilot's own state/logs/results (operator-only data)"
            broad = broad_scan_violation(cmd, workdir, extra_roots, read_roots)
            if broad:
                return (f"Error: Refusing broad recursive scan outside allowed roots: {broad} "
                        f"({allowed_summary(workdir, extra_roots, read_roots)}). "
                        "Narrow the search path or add @read=<path>.")
            violation = command_path_violation(cmd, workdir, extra_roots)
            if violation:
                return (f"Error: Refusing mutating command on path outside allowed roots: "
                        f"{violation} ({allowed_summary(workdir, extra_roots, read_roots)})")
            if SUDO_RE.search(cmd):
                return "Error: sudo is not available. Write a script for the user to run; do not attempt root actions."
            if OPEN_RE.search(cmd) or GUI_LAUNCH_RE.search(cmd):
                return "Error: GUI launches are not allowed (they block the loop). Use non-blocking checks instead (pgrep, systemctl, file reads)."
            env = dict(os.environ)
            env.pop("DISPLAY", None)
            env.pop("WAYLAND_DISPLAY", None)
            proc = subprocess.Popen(
                cmd, shell=True, cwd=workdir, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, start_new_session=True,
            )
            try:
                output, _ = proc.communicate(timeout=command_timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    proc.kill()
                output, _ = proc.communicate()
                return f"Error: Command timed out after {command_timeout}s (process group killed)"
            if len(output) > MAX_RESULT_CHARS:
                output = output[:MAX_RESULT_CHARS] + "\n...(truncated)..."
            return f"Exit code: {proc.returncode}\n{output}"

        elif name == "list_directory":
            if is_agent_artifact(args.get("path", "."), workdir):
                return "Error: Refusing to list autopilot's own state/logs/results (operator-only data)"
            path, confined_error = resolve_confined(args.get("path", "."), workdir, list(extra_roots) + list(read_roots))
            if confined_error:
                return confined_error
            if not path.exists():
                return f"Error: Directory not found: {path}"
            entries = []
            for entry in sorted(path.iterdir()):
                if is_agent_artifact(entry, workdir):
                    continue
                suffix = "/" if entry.is_dir() else ""
                entries.append(f"{entry.name}{suffix}")
            return "\n".join(entries) if entries else "(empty directory)"

        else:
            return f"Error: Unknown tool: {name}"

    except Exception as e:
        return f"Error: {e}"


# ── LLM call with bounded retry ───────────────────────────────────────────

def call_llm(messages, model, lmstudio_url, timeout=DEFAULT_CALL_TIMEOUT,
             retries=DEFAULT_MAX_CALL_RETRIES, on_retry=None):
    """Call LM Studio API with bounded retry. Returns (message, meta)."""
    import urllib.request
    import urllib.error

    url = f"{lmstudio_url}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",
        "max_tokens": 8192,
        "temperature": 0.2,
        "enable_thinking": False,
    }
    data = json.dumps(payload).encode("utf-8")
    last_error = None

    for attempt in range(retries + 1):
        if attempt:
            delay = 2 * attempt
            if on_retry:
                on_retry(f"[retry] attempt {attempt}/{retries} after: {last_error}; waiting {delay}s")
            time.sleep(delay)
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}
        )
        start = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            choice = result["choices"][0]
            msg = choice["message"]
            meta = {
                "attempts": attempt + 1,
                "call_seconds": round(time.monotonic() - start, 1),
                "messages": len(messages),
                "payload_chars": len(data),
                "reasoning_chars": len(msg.get("reasoning_content") or ""),
                "finish_reason": choice.get("finish_reason"),
            }
            return msg, meta
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            last_error = f"LM Studio HTTP {e.code}: {body[:300]}"
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"

    # Log the failing payload shape before giving up — makes post-mortems possible.
    raise RuntimeError(
        f"LLM call failed after {retries + 1} attempts: {last_error} "
        f"(payload: {len(messages)} messages, {len(data)} chars)"
    )


# ── Steering ──────────────────────────────────────────────────────────────

MAX_STEER_MESSAGES = 20
MAX_STEER_CHARS = 2000


def read_steering(steer_file, offset):
    """Read new JSONL/plain steering messages from offset. Returns (messages, new_offset)."""
    if not steer_file:
        return [], offset
    path = Path(steer_file)
    try:
        with open(path, "r") as f:
            f.seek(offset)
            data = f.read()
            new_offset = f.tell()
    except OSError:
        return [], offset

    messages = []
    for line in data.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            item = {"message": line}
        text = item.get("message") if isinstance(item, dict) else str(item)
        if text:
            messages.append(str(text)[:MAX_STEER_CHARS])
    return messages, new_offset


# ── Model availability ────────────────────────────────────────────────────

def ensure_model_loaded(model, lmstudio_url, context=65536, timeout=120):
    """Load the requested model into LM Studio if no instance is loaded."""
    import urllib.request
    base = lmstudio_url.rstrip("/")

    def request(path, payload=None, req_timeout=10):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=req_timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        models = request("/api/v1/models", req_timeout=5).get("models", [])
        for item in models:
            if item.get("key") == model and item.get("loaded_instances"):
                return True, "already loaded"
        loaded = request("/api/v1/models/load", {
            "model": model,
            "context_length": context,
            "offload_kv_cache_to_gpu": True,
            "parallel": 1,
        }, req_timeout=timeout)
        return True, f"loaded {loaded.get('instance_id', model)}"
    except Exception as e:
        return False, f"could not ensure model load: {e}"


# ── Context hygiene ────────────────────────────────────────────────────────

def slim_message(msg):
    """Return only what must go back to the model; drop reasoning_content etc.

    Flint (and other thinking models) emit reasoning_content; re-sending it on
    later turns balloons payload/context for no benefit. Keep role, content,
    tool_calls. Never mutate the caller's message.
    """
    out = {"role": msg.get("role") or "assistant", "content": msg.get("content")}
    tool_calls = msg.get("tool_calls") or []
    if tool_calls:
        out["tool_calls"] = tool_calls
    return out


def _payload_len(messages):
    try:
        return sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
    except Exception:
        return sum(len(str(m)) for m in messages)


def enforce_context_budget(messages, max_chars=MAX_CONTEXT_CHARS):
    """Bound accumulated payload by truncating OLD contents in place.

    Never removes messages (would break tool_call/tool pairing); never touches
    system prompt, original directive, or the most recent KEEP_RECENT_MESSAGES.
    Escalates gradually: trim old tool outputs, then old assistant text, then
    elide old tool outputs entirely.
    """
    if _payload_len(messages) <= max_chars:
        return messages

    cutoff = max(1, len(messages) - KEEP_RECENT_MESSAGES)
    protected_head = 2  # system + original task

    def trim(role, replacement, limit=TRIMMED_CONTENT_CHARS):
        for m in messages[protected_head:cutoff]:
            if m.get("role") != role:
                continue
            content = m.get("content")
            if not isinstance(content, str):
                continue
            if replacement is None:
                if len(content) > limit:
                    m["content"] = content[:limit] + "\n...(older output truncated to fit context)..."
            elif len(content) > limit:
                m["content"] = replacement
            if _payload_len(messages) <= max_chars:
                return True
        return False

    if trim("tool", None):
        return messages
    if trim("assistant", None):
        return messages
    if trim("tool", "[older tool output elided to fit context]", limit=0):
        return messages
    if trim("assistant", "[older assistant output elided to fit context]", limit=0):
        return messages
    return messages


# ── Agent loop ─────────────────────────────────────────────────────────────

def run_task(task_text, model, workdir, lmstudio_url, max_iterations=DEFAULT_MAX_ITERATIONS,
             task_timeout=DEFAULT_TASK_TIMEOUT, call_timeout=DEFAULT_CALL_TIMEOUT,
             max_call_retries=DEFAULT_MAX_CALL_RETRIES,
             command_timeout=DEFAULT_COMMAND_TIMEOUT,
             log_path=None, prior_log="", deadline=None, loop_guard=True, metrics=None,
             extra_roots=(), read_roots=(), steer_file=None):
    """Run one task. Returns (success, output, duration). Log is written incrementally.

    max_iterations <= 0 and task_timeout <= 0 mean no limit; per-call timeout stays.
    metrics: optional dict filled with end-to-end counters (accumulates if reused).
    """
    if metrics is None:
        metrics = {}
    for key in ("llm_calls", "llm_seconds", "reasoning_chars", "tool_calls", "tool_seconds", "call_retries"):
        metrics.setdefault(key, 0)
    metrics.setdefault("max_payload_chars", 0)
    metrics.setdefault("iterations", 0)
    metrics.setdefault("first_write_iteration", None)

    def on_call_retry(line):
        metrics["call_retries"] += 1
        emit(line)

    start = time.time()
    end_time = start + task_timeout if task_timeout and task_timeout > 0 else None
    if deadline is not None:
        end_time = deadline if end_time is None else min(end_time, deadline)

    log_lines = []

    def emit(line):
        line = str(line)
        log_lines.append(line)
        if log_path:
            with open(log_path, "a") as f:
                f.write(line + "\n")

    if log_path:
        header = ""
        if prior_log:
            header = ("[continuation] Tail of previous attempt:\n"
                      + prior_log[-MAX_PRIOR_LOG_CHARS:] + "\n[end of previous attempt]\n")
        log_path.write_text(header + f"[directive] {task_text}\n")

    preamble = (f"[environment] working directory: {workdir}. "
                f"{allowed_summary(workdir, extra_roots, read_roots)}. "
                "GUI launches, sudo, and writes to protected system paths are blocked. "
                "First check whether the requested state already exists; if it does, "
                "verify once and report DONE without changing anything. "
                "If the directive needs access or actions outside these permissions, stop immediately "
                "with NOT DONE and state the exact missing permission or blocked action. "
                "Do not retry the same refusal.")
    if "/" in read_roots or "/" in extra_roots:
        emit("[warn] wide filesystem access (/); narrow @read/@allow paths for safer, faster runs")
    if re.search(r"\b(?:open\s+on\s+(?:the\s+)?screen|notepad|launch\s+(?:an?\s+)?(?:app|gui|window))\b",
                 task_text, re.IGNORECASE):
        emit("[warn] directive mentions a GUI/screen action; GUI launches are blocked — report NOT DONE if required")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": preamble},
        {"role": "user", "content": task_text},
    ]
    if prior_log:
        messages.append({
            "role": "user",
            "content": "A previous attempt was interrupted. Its log is above. "
                       "Verify what was already done, then finish only the original directive "
                       "without redoing completed work.",
        })

    recent_calls = []
    scope_reminder_sent = False
    steer_offset = 0
    steer_count = 0
    consecutive_refusals = 0
    stalled_reads = 0
    write_nudge_sent = False
    nudge_ignored = 0
    last_result = "none"

    iterations = range(max_iterations) if max_iterations > 0 else itertools.count()
    for iteration in iterations:
        metrics["iterations"] = iteration + 1

        if steer_file:
            new_messages, steer_offset = read_steering(steer_file, steer_offset)
            for steer_text in new_messages:
                if steer_count >= MAX_STEER_MESSAGES:
                    break
                steer_count += 1
                emit(f"[steer] {steer_text[:200]}")
                messages.append({"role": "user", "content": f"[user steering] {steer_text}"})
            metrics["steer_messages"] = steer_count

        remaining = None if end_time is None else end_time - time.time()
        if remaining is not None and remaining <= 5:
            emit(f"[stop] Time budget reached after {time.time() - start:.1f}s")
            metrics["outcome"] = "stalled"
            return False, "\n".join(log_lines), time.time() - start

        enforce_context_budget(messages)
        emit(f"[call] iter={iteration + 1} sending request")

        call_timeout_this = call_timeout if remaining is None else max(5, min(call_timeout, remaining - 2))
        try:
            msg, meta = call_llm(
                messages, model, lmstudio_url,
                timeout=call_timeout_this,
                retries=max_call_retries, on_retry=on_call_retry,
            )
        except Exception as e:
            emit(f"[error] {e}")
            return False, "\n".join(log_lines), time.time() - start

        metrics["llm_calls"] += 1
        metrics["llm_seconds"] += float(meta.get("call_seconds") or 0)
        metrics["reasoning_chars"] += int(meta.get("reasoning_chars") or 0)
        metrics["max_payload_chars"] = max(metrics["max_payload_chars"], int(meta.get("payload_chars") or 0))
        metrics["last_finish_reason"] = meta.get("finish_reason")

        emit(f"[llm] iter={iteration + 1} {meta['call_seconds']}s "
             f"finish={meta['finish_reason']} reasoning={meta['reasoning_chars']}ch "
             f"payload={meta['messages']}msgs/{meta['payload_chars']}ch")

        messages.append(slim_message(msg))
        tool_calls = msg.get("tool_calls") or []
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""

        if not tool_calls:
            emit(f"[assistant] {content}")
            finish_reason = meta.get("finish_reason")

            if finish_reason == "length":
                emit("[stop] Model output truncated (finish_reason=length); not marking task complete")
                return False, "\n".join(log_lines), time.time() - start

            if not content.strip():
                if reasoning:
                    emit("[assistant] (reasoning only)")
                return False, "\n".join(log_lines), time.time() - start

            blocked = "NOT DONE" in content.upper() or "BLOCKED BY" in content.upper()
            if blocked:
                emit("[stop] Model reported NOT DONE / blocked")
                metrics["outcome"] = "blocked" if "BLOCKED" in content.upper() else "partial"
                return False, "\n".join(log_lines), time.time() - start

            # The model's final answer is its own verdict; the engine does not
            # judge semantic success. It is recorded in the log/result as-is.
            metrics["outcome"] = "done"
            return True, "\n".join(log_lines), time.time() - start

        call_sig = tuple(sorted(
            (tc["function"]["name"], tc["function"].get("arguments", ""))
            for tc in tool_calls
        ))
        recent_calls.append(call_sig)
        if loop_guard and len(recent_calls) >= 3 and recent_calls[-1] == recent_calls[-2] == recent_calls[-3]:
            emit("[stop] Same tool call repeated 3 times — stopping as failure")
            metrics["outcome"] = "stalled"
            return False, "\n".join(log_lines), time.time() - start

        for tc in tool_calls:
            func_name = tc["function"]["name"]
            try:
                func_args = json.loads(tc["function"]["arguments"])
            except (json.JSONDecodeError, TypeError):
                func_args = {}
            tool_id = tc.get("id") or func_name

            emit(f"[tool] {func_name}({json.dumps(func_args)[:200]})")
            tool_started = time.monotonic()
            result = execute_tool(func_name, func_args, workdir, command_timeout, extra_roots, read_roots)
            metrics["tool_calls"] += 1
            metrics["tool_seconds"] += time.monotonic() - tool_started
            emit(f"[result] {result[:500]}")
            messages.append({
                "role": "tool", "tool_call_id": tool_id, "content": result,
            })
            last_result = result[:500]

            is_refusal = result.startswith("Error:") and any(
                word in result for word in ("Refusing", "outside allowed", "blocked", "protected")
            )
            if is_refusal:
                consecutive_refusals += 1
                if loop_guard and consecutive_refusals >= 3:
                    emit(f"[stop] Blocked by repeated permission refusals: {last_result}")
                    metrics["outcome"] = "blocked"
                    return False, "\n".join(log_lines), time.time() - start
            else:
                consecutive_refusals = 0

            wrote = False
            if func_name in ("write_file", "replace_in_file") and not result.startswith("Error:"):
                wrote = True
            elif func_name == "run_command" and result.startswith("Exit code:"):
                cmd = str(func_args.get("command") or "")
                redir_targets = [t for t in REDIRECT_RE.findall(cmd) if t not in SAFE_REDIRECT_TARGETS]
                wrote = bool(MUTATING_COMMAND_RE.search(cmd) or redir_targets)

            if wrote:
                stalled_reads = 0
                if metrics.get("first_write_iteration") is None:
                    metrics["first_write_iteration"] = iteration + 1
            elif func_name in ("read_file", "list_directory", "run_command") and not result.startswith("Error:"):
                stalled_reads += 1
                if write_nudge_sent:
                    nudge_ignored += 1
                if not write_nudge_sent and stalled_reads >= 10:
                    write_nudge_sent = True
                    metrics["write_nudges"] = 1
                    emit("[nudge] 10 exploration calls with no writes; write your result now or report NOT DONE with the exact blocker")
                    messages.append({
                        "role": "user",
                        "content": "You have read enough. Stop exploring and either make the required change "
                                   "or write the requested result file now. If something is blocked by "
                                   "permissions or missing capability, reply NOT DONE and name the exact blocker.",
                    })
                elif loop_guard and (stalled_reads >= 20 or nudge_ignored >= 5):
                    emit(f"[stop] Stalled: {stalled_reads} exploration calls with no writes after nudge "
                         f"({nudge_ignored} ignored)")
                    metrics["outcome"] = "stalled"
                    return False, "\n".join(log_lines), time.time() - start

        # One gentle scope reminder midway; prevents drift without extra LLM calls.
        if not scope_reminder_sent and iteration >= 9:
            scope_reminder_sent = True
            messages.append({
                "role": "user",
                "content": "Scope reminder: finish only the original directive. "
                           "No extra tests, docs, refactoring, or unrelated tasks. "
                           "Report DONE with evidence, or NOT DONE with the exact blocker.",
            })

    emit(f"[stop] Max iterations ({max_iterations}) reached")
    metrics["outcome"] = "stalled"
    return False, "\n".join(log_lines), time.time() - start


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Flint Autopilot Task Churner")
    parser.add_argument("tasks_file", nargs="?", default=DEFAULT_TASKS_FILE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workdir", default=DEFAULT_WORKDIR)
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--delay", type=int, default=DEFAULT_DELAY)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    parser.add_argument("--no-limits", action="store_true",
                        help="Disable iteration/task/run limits and the repeat-call guard (per-call timeout stays)")
    parser.add_argument("--lmstudio-url", default=DEFAULT_LMSTUDIO_URL)
    parser.add_argument("--call-timeout", type=int, default=DEFAULT_CALL_TIMEOUT)
    parser.add_argument("--max-call-retries", type=int, default=DEFAULT_MAX_CALL_RETRIES)
    parser.add_argument("--task-timeout", type=int, default=DEFAULT_TASK_TIMEOUT)
    parser.add_argument("--run-timeout", type=int, default=DEFAULT_RUN_TIMEOUT)
    parser.add_argument("--command-timeout", type=int, default=DEFAULT_COMMAND_TIMEOUT)
    parser.add_argument("--allow-path", action="append", default=[],
                        help="Extra directory allowed for file tools and mutating commands (repeatable)")
    parser.add_argument("--steer-file", default=None,
                        help="JSONL file of user messages injected between iterations")
    args = parser.parse_args()
    if args.no_limits:
        args.max_iterations = 0
        args.task_timeout = 0
        args.run_timeout = 0

    tasks_file = Path(args.tasks_file)
    if not tasks_file.exists():
        print(f"Error: Task file not found: {tasks_file}")
        sys.exit(1)

    tasks = parse_tasks(tasks_file)
    if not tasks:
        print("No tasks found in file.")
        sys.exit(1)

    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not acquire_lock():
        print("Error: another autopilot is already running (lock busy)")
        sys.exit(1)

    state = load_state()
    completed_ids = set(state.get("completed", []))
    tasks_discovered = len(tasks)
    already_completed = 0

    if args.resume:
        original_tasks = list(tasks)
        tasks = [(tid, text, allowed, ro) for tid, text, allowed, ro in tasks if tid not in completed_ids]
        already_completed = len(original_tasks) - len(tasks)
        print(f"Resuming: {len(tasks)} tasks remaining ({len(completed_ids)} already done total; "
              f"{already_completed} already completed in this task list)")

    if args.dry_run:
        print(f"\n{'=' * 60}")
        print(f"  DRY RUN — {len(tasks)} tasks")
        print(f"{'=' * 60}\n")
        for tid, text, allowed, readonly in tasks:
            parts = []
            if readonly: parts.append(f"read: {', '.join(readonly)}")
            if allowed: parts.append(f"write: {', '.join(allowed)}")
            suffix = f"  ({'; '.join(parts)})" if parts else ""
            print(f"  [{tid}] {text}{suffix}")
        print(f"\nModel: {args.model}")
        print(f"Workdir: {workdir}")
        print(f"LM Studio: {args.lmstudio_url}")
        print(f"Budgets: task={args.task_timeout}s run={args.run_timeout}s")
        return

    if not args.dry_run:
        model_ok, model_msg = ensure_model_loaded(args.model, args.lmstudio_url)
        print(f"  Model check: {model_msg}", flush=True)
        if not model_ok:
            print(f"Error: {model_msg}; starting run anyway (will fail fast on first call)", flush=True)

    if not state.get("started"):
        state["started"] = datetime.now().isoformat()
        save_state(state)

    total = len(tasks)
    run_deadline = time.time() + args.run_timeout if args.run_timeout > 0 else None

    print(f"\n{'=' * 60}")
    print(f"  FLINT AUTOPILOT — {total} tasks")
    print(f"  Model: {args.model}")
    print(f"  Workdir: {workdir}")
    print(f"  LM Studio: {args.lmstudio_url}")
    print(f"  Budgets: task={args.task_timeout}s run={args.run_timeout}s call={args.call_timeout}s")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'=' * 60}\n", flush=True)

    skipped = 0
    completed_this_run = 0
    failed_this_run = 0
    failed_this_run_ids = []
    run_metrics = {"llm_calls": 0, "llm_seconds": 0.0, "tool_calls": 0, "tool_seconds": 0.0, "reasoning_chars": 0, "call_retries": 0, "max_payload_chars": 0}
    for i, (tid, text, task_allowed, task_readonly) in enumerate(tasks, 1):
        if run_deadline and time.time() >= run_deadline:
            print(f"\n[stop] Run time budget ({args.run_timeout}s) reached — "
                  f"{total - i + 1} task(s) left for the next run", flush=True)
            skipped = total - i + 1
            break

        print(f"\n{'─' * 60}")
        print(f"  Task {i}/{total} (ID: {tid})")
        print(f"  {text}")
        if task_readonly or task_allowed:
            bits = []
            if task_readonly: bits.append(f"read: {', '.join(task_readonly)}")
            if task_allowed: bits.append(f"write: {', '.join(task_allowed)}")
            print(f"  permissions: {'; '.join(bits)}")
        print(f"{'─' * 60}", flush=True)

        log_path = LOGS_DIR / f"task_{tid:03d}.log"
        result_path = RESULTS_DIR / f"task_{tid:03d}.json"

        prior_log = ""
        if args.resume and state.get("in_progress") == tid and log_path.exists():
            prior_log = log_path.read_text()

        state["in_progress"] = tid
        state["current"] = tid
        save_state(state)

        attempts = 0
        success = False
        output = ""
        duration = 0
        metrics = {}

        while attempts <= args.max_retries and not success:
            if attempts > 0:
                print(f"  Retry {attempts}/{args.max_retries}...", flush=True)
                time.sleep(3)

            attempts += 1

            task_budget = args.task_timeout
            if run_deadline:
                task_budget = min(task_budget, max(10, run_deadline - time.time()))

            success, output, duration = run_task(
                text, args.model, str(workdir), args.lmstudio_url,
                max_iterations=args.max_iterations,
                task_timeout=task_budget,
                call_timeout=args.call_timeout,
                max_call_retries=args.max_call_retries,
                command_timeout=args.command_timeout,
                log_path=log_path,
                prior_log=prior_log if attempts == 1 else "",
                deadline=run_deadline,
                loop_guard=not args.no_limits,
                metrics=metrics,
                extra_roots=list(args.allow_path) + list(task_allowed),
                read_roots=task_readonly,
                steer_file=args.steer_file,
            )

            if success:
                print(f"  ✅ Completed in {duration:.1f}s", flush=True)
            else:
                label = metrics.get("outcome", "failed")
                print(f"  ❌ Failed ({label}) in {duration:.1f}s", flush=True)
                print(f"     {output[-300:]}", flush=True)

        result = {
            "task_id": tid,
            "task": text,
            "success": success,
            "status": "done" if success else metrics.get("outcome", "failed"),
            "duration": round(duration, 1),
            "retries": max(0, attempts - 1),
            "metrics": metrics,
            "timestamp": datetime.now().isoformat(),
            "log_file": str(log_path),
        }
        result_path.write_text(json.dumps(result, indent=2))
        print(f"  Metrics: llm_calls={metrics.get('llm_calls', 0)} "
              f"llm_seconds={metrics.get('llm_seconds', 0):.1f} "
              f"tool_calls={metrics.get('tool_calls', 0)} "
              f"tool_seconds={metrics.get('tool_seconds', 0):.1f} "
              f"reasoning_chars={metrics.get('reasoning_chars', 0)} "
              f"max_payload_chars={metrics.get('max_payload_chars', 0)} "
              f"call_retries={metrics.get('call_retries', 0)}", flush=True)
        for key in ("llm_calls", "tool_calls", "reasoning_chars", "call_retries"):
            run_metrics[key] += metrics.get(key, 0)
        for key in ("llm_seconds", "tool_seconds"):
            run_metrics[key] += metrics.get(key, 0)
        run_metrics["max_payload_chars"] = max(run_metrics["max_payload_chars"], metrics.get("max_payload_chars", 0))

        if success:
            completed_this_run += 1
            if tid not in state["completed"]:
                state["completed"].append(tid)
            if tid in state["failed"]:
                state["failed"].remove(tid)
        else:
            failed_this_run += 1
            failed_this_run_ids.append(tid)
            if tid not in state["failed"]:
                state["failed"].append(tid)
        state["in_progress"] = None
        save_state(state)

        if i < total and not (run_deadline and time.time() >= run_deadline):
            print(f"\n  Waiting {args.delay}s before next task...", flush=True)
            time.sleep(args.delay)

    print(f"\n{'=' * 60}")
    if skipped:
        print("  AUTOPILOT STOPPED")
    elif failed_this_run:
        print("  AUTOPILOT COMPLETE WITH FAILURES")
    else:
        print("  AUTOPILOT COMPLETE")
    print(f"  Completed this run: {completed_this_run}")
    print(f"  Completed total: {len(state['completed'])}")
    print(f"  Already completed: {already_completed}")
    print(f"  Failed this run: {failed_this_run}")
    print(f"  Failed total: {len(state['failed'])}")
    print(f"  Skipped: {skipped}")
    print(f"  Scheduled: {total}")
    print(f"  Discovered: {tasks_discovered}")
    print(f"  LLM calls: {run_metrics['llm_calls']} "
          f"({run_metrics['llm_seconds']:.1f}s, "
          f"reasoning {run_metrics['reasoning_chars']} chars, "
          f"max payload {run_metrics['max_payload_chars']} chars)")
    print(f"  Tool calls: {run_metrics['tool_calls']} ({run_metrics['tool_seconds']:.1f}s)")
    print(f"  Call retries: {run_metrics['call_retries']}")
    print(f"{'=' * 60}", flush=True)

    if failed_this_run_ids:
        print(f"\n  Failed tasks (this run): {failed_this_run_ids}")
    if state["failed"]:
        print(f"  Failed tasks total: {state['failed']}")
    if failed_this_run_ids or state["failed"]:
        print(f"  Logs: {LOGS_DIR}/")
        print("  Re-run with: python3 autopilot.py --resume")


if __name__ == "__main__":
    main()
