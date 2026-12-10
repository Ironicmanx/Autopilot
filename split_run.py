#!/usr/bin/env python3
"""Minimal scout -> split -> scoped patch workers -> verify dispatcher.

Reuses autopilot.run_task. Keeps one flat controller; no multi-agent layers.
Every subtask gets fresh context, checkpointed results, bounded calls + time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR))

import autopilot  # noqa: E402
from autopilot import execute_tool, run_task  # noqa: E402

MAX_CONTEXT_CHARS_PER_PART = autopilot.MAX_CONTEXT_CHARS
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".cache"}
SECRET_NAME_RE = re.compile(
    r"(^\.env|\.env$|auth_config|password|passwd|secret|token|vault\.json|id_rsa|id_ed25519|\.pem$|\.key$)",
    re.IGNORECASE,
)
SOURCE_EXTS = {".py", ".js", ".ts", ".jsx", ".tsx", ".json", ".md", ".css", ".html", ".yml", ".yaml", ".toml"}
ROUTE_RE = re.compile(r"\bapp\.(get|post|patch|delete|put)\s*\(\s*['\"]([^'\"]+)", re.IGNORECASE)
SYMBOL_RE = re.compile(r"^(?:async\s+)?(?:function\s+([A-Za-z_$][\w$]*)|class\s+([A-Za-z_$][\w$]*)|def\s+([A-Za-z_]\w*))", re.MULTILINE)
READ_ONLY_GOAL_RE = re.compile(
    r"^(?:read|analy[sz]e|review|scan|inspect|identify|explore|understand|list|check|verify|test)\b",
    re.IGNORECASE,
)

_ORIGINAL_CALL_LLM = autopilot.call_llm
_ORIGINAL_EXECUTE_TOOL = autopilot.execute_tool


def checked_execute_tool(name, args, workdir, command_timeout=autopilot.DEFAULT_COMMAND_TIMEOUT):
    """Dispatcher-only tool guard; checks are separate. Restore in run_split_task."""
    if name == "run_command":
        command = str((args or {}).get("command") or "")
        if blocked := check_is_blocked(command):
            return f"Error: {blocked}; command not run"
        if autopilot.SUDO_RE.search(command) or autopilot.OPEN_RE.search(command) or autopilot.GUI_LAUNCH_RE.search(command):
            return "Error: sudo/GUI command blocked; command not run"
    return _ORIGINAL_EXECUTE_TOOL(name, args, workdir, command_timeout)


def _atomic_write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def _hard_timeout_handler(signum, frame):
    raise TimeoutError("hard per-call timeout")


def call_llm_hard(messages, model, lmstudio_url, timeout=120, retries=0, on_retry=None):
    """call_llm + total wall-clock per-call deadline; force no retries."""
    hard_seconds = max(1.0, float(timeout or 1))
    can_alarm = hasattr(signal, "SIGALRM") and os.name == "posix"
    previous_handler = previous_timer = None
    if can_alarm:
        try:
            previous_handler = signal.signal(signal.SIGALRM, _hard_timeout_handler)
            previous_timer = signal.setitimer(signal.ITIMER_REAL, hard_seconds)
        except ValueError:
            can_alarm = False  # not main thread; keep socket + caller budgets

    try:
        return _ORIGINAL_CALL_LLM(
            messages,
            model,
            lmstudio_url,
            timeout=hard_seconds,
            retries=0,  # dispatcher retries whole subtasks explicitly, never endlessly
            on_retry=None,
        )
    finally:
        if can_alarm or previous_handler is not None:
            try:
                if can_alarm:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                if previous_handler is not None:
                    signal.signal(signal.SIGALRM, previous_handler)
                if can_alarm and previous_timer:
                    signal.setitimer(signal.ITIMER_REAL, previous_timer[0], previous_timer[1])
            except ValueError:
                pass


def call_llm_text_hard(messages, model, lmstudio_url, timeout=120):
    """One bounded plain-text/JSON call; no tool schemas, no retries."""
    import urllib.request

    hard_seconds = max(1.0, float(timeout or 1))
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": 8192,
        "temperature": 0.2,
        "enable_thinking": False,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    url = f"{lmstudio_url}/v1/chat/completions"

    can_alarm = hasattr(signal, "SIGALRM") and os.name == "posix"
    previous_handler = previous_timer = None
    if can_alarm:
        try:
            previous_handler = signal.signal(signal.SIGALRM, _hard_timeout_handler)
            previous_timer = signal.setitimer(signal.ITIMER_REAL, hard_seconds)
        except ValueError:
            can_alarm = False

    try:
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        started = time.monotonic()
        with urllib.request.urlopen(req, timeout=hard_seconds) as resp:
            result = json.loads(resp.read().decode("utf-8"))
        choice = result["choices"][0]
        msg = choice["message"]
        meta = {
            "call_seconds": round(time.monotonic() - started, 1),
            "messages": len(messages),
            "payload_chars": len(data),
            "reasoning_chars": len(msg.get("reasoning_content") or ""),
            "finish_reason": choice.get("finish_reason"),
            "attempts": 1,
        }
        return msg, meta
    finally:
        if can_alarm or previous_handler is not None:
            try:
                if can_alarm:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                if previous_handler is not None:
                    signal.signal(signal.SIGALRM, previous_handler)
                if can_alarm and previous_timer:
                    signal.setitimer(signal.ITIMER_REAL, previous_timer[0], previous_timer[1])
            except ValueError:
                pass


def _safe_rel_path(root: Path, value: str, *, allow_new=False) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("path must be a non-empty string")
    if value.startswith(("/", "~")) or ".." in Path(value).parts:
        raise ValueError(f"unsafe path: {value}")
    rel = Path(value.replace("\\", "/"))
    target = (root / rel).resolve(strict=False)
    target.relative_to(root)
    if any(part in SKIP_DIRS or part == ".git" for part in rel.parts):
        raise ValueError(f"unsafe path component: {value}")
    if SECRET_NAME_RE.search(rel.name):
        raise ValueError(f"secret-like path not allowed: {value}")
    if not allow_new and target.exists() and target.is_symlink():
        raise ValueError(f"symlink not allowed: {value}")
    return rel.as_posix()


def _read_limited(path: Path, max_chars=4000) -> str:
    try:
        return path.read_text(errors="replace")[:max_chars]
    except Exception:
        return ""


def _redact_secrets(text: str) -> str:
    secret_line = re.compile(
        r"\b(password|passcode|token|secret|api[_-]?key|authorization|private[_-]?key|session)\b",
        re.IGNORECASE,
    )
    safe_lines = ["[REDACTED secret-like line]" if secret_line.search(line) else line for line in text.splitlines()]
    return "\n".join(safe_lines)


def scout_repo(workdir: Path, original_task: str, max_files=80, max_snippets=12):
    """Short local repo map. No full-file dump, no secret-like files."""
    root = workdir.resolve()
    files = []
    for p in sorted(root.rglob("*")):
        if len(files) >= max_files:
            break
        if not p.is_file() or p.is_symlink():
            continue
        try:
            rel = p.relative_to(root).as_posix()
        except ValueError:
            continue
        parts = Path(rel).parts
        if any(part in SKIP_DIRS for part in parts):
            continue
        if SECRET_NAME_RE.search(p.name):
            continue
        if p.suffix.lower() not in SOURCE_EXTS and p.name != "Dockerfile":
            continue
        try:
            size = p.stat().st_size
        except OSError:
            size = 0
        files.append({"path": rel, "chars": size})

    routes = []
    symbols = []
    for item in files:
        if item["chars"] > 500_000:
            continue
        p = root / item["path"]
        text = _read_limited(p, 120_000)
        for match in ROUTE_RE.finditer(text):
            routes.append({"method": match.group(1).upper(), "path": match.group(2), "file": item["path"]})
            if len(routes) >= 120:
                break
        for match in SYMBOL_RE.finditer(text[:60_000]):
            name = next((g for g in match.groups() if g), "")
            if name:
                symbols.append({"name": name, "file": item["path"]})
            if len(symbols) >= 120:
                break

    keywords = {w.lower() for w in re.findall(r"[A-Za-z_]{4,}", original_task)}
    keywords -= {"that", "this", "with", "from", "into", "only", "task", "project", "server", "code", "make"}
    snippets = []
    for item in files:
        if len(snippets) >= max_snippets:
            break
        p = root / item["path"]
        text = _read_limited(p, 100_000)
        if not text:
            continue
        lower = text.lower()
        hits = [k for k in keywords if k in lower]
        if not hits:
            continue
        pos = max(0, lower.find(hits[0]) - 400)
        snippets.append({"file": item["path"], "matched": hits[:5], "text": _redact_secrets(text[pos:pos + 1400])})

    return {"files": files, "routes": routes[:120], "symbols": symbols[:120], "snippets": snippets}


def _extract_json(text: str):
    original_text = text or ""
    text = original_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start_candidates = [i for i in (text.find("["), text.find("{")) if i >= 0]
    if not start_candidates:
        raise ValueError("planner returned no JSON; content=" + repr(original_text[:1000]))
    start = min(start_candidates)
    end = max(text.rfind("]"), text.rfind("}"))
    if end <= start:
        raise ValueError("planner returned incomplete JSON; content=" + repr(original_text[:1000]))
    return json.loads(text[start:end + 1])


def validate_subtasks(raw, root: Path, max_subtasks=8):
    """Validate + normalize strict subtask schema; reject invented unsafe scope."""
    if isinstance(raw, dict):
        raw = raw.get("subtasks")
    if not isinstance(raw, list) or not raw:
        raise ValueError("planner must return a non-empty subtasks list")
    if len(raw) > max_subtasks:
        raise ValueError(f"too many subtasks: {len(raw)} > {max_subtasks}")

    subtasks = []
    for i, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            raise ValueError("subtask must be object")
        goal = item.get("goal") or item.get("title")
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("subtask goal required")
        files_raw = item.get("files") or item.get("file") or []
        if isinstance(files_raw, str):
            files_raw = [files_raw]
        if not isinstance(files_raw, list) or not all(isinstance(f, str) for f in files_raw):
            raise ValueError("files must be list of strings")
        files = [_safe_rel_path(root, f, allow_new=True) for f in files_raw]
        checks_raw = item.get("checks") or item.get("acceptance") or []
        if isinstance(checks_raw, str):
            checks_raw = [checks_raw]
        if not isinstance(checks_raw, list) or not all(isinstance(c, str) and c.strip() for c in checks_raw):
            raise ValueError("checks must be list of strings")
        if autopilot.SUDO_RE.search("\n".join(checks_raw)) or autopilot.GUI_LAUNCH_RE.search("\n".join(checks_raw)):
            raise ValueError("checks contain blocked sudo/GUI command")
        instructions = item.get("instructions") or item.get("details") or ""
        if not isinstance(instructions, str):
            raise ValueError("instructions must be string")
        instructions = instructions.strip()
        find = str(item.get("find") or "").strip()
        scope = str(item.get("scope") or "").strip()
        change_required = bool(item.get("change_required") or item.get("require_change") or item.get("requires_change"))

        if READ_ONLY_GOAL_RE.match(goal.strip()):
            raise ValueError("read/analyze/verify-only subtask rejected; verification belongs in checks/final_checks")

        if change_required:
            missing = []
            if not files: missing.append("files")
            if not find: missing.append("find")
            if not scope: missing.append("scope")
            if not instructions: missing.append("instructions")
            if not checks_raw: missing.append("checks")
            if missing:
                raise ValueError("change_required subtask missing concrete fields: " + ",".join(missing))

        subtasks.append({
            "id": i,
            "goal": goal.strip(),
            "files": list(dict.fromkeys(files)),
            "find": find,
            "scope": scope or goal.strip(),
            "instructions": instructions,
            "checks": checks_raw,
            "change_required": change_required,
            "depends_on": item.get("depends_on") or [],
        })

    ids = {s["id"] for s in subtasks}
    # Output order is topological; ids are reassigned 1..N, dependencies point backward.
    for s in subtasks:
        deps = s["depends_on"]
        if isinstance(deps, int):
            deps = [deps]
        if not isinstance(deps, list):
            raise ValueError("depends_on must be list")
        try:
            deps_int = [int(d) for d in deps]
        except (TypeError, ValueError):
            raise ValueError("depends_on ids must be integers") from None
        if any(d < 1 or d > s["id"] - 1 for d in deps_int):
            raise ValueError("invalid depends_on id; only earlier listed ids are allowed")
        s["depends_on"] = sorted(set(deps_int))

    # Cycle rejection retained as defense in depth; ordering checks above are stricter.
    temporary, permanent = set(), set()
    def visit(sid):
        if sid in permanent:
            return
        if sid in temporary:
            raise ValueError("dependency cycle")
        temporary.add(sid)
        for dep in subtasks[sid - 1]["depends_on"]:
            visit(dep)
        temporary.remove(sid)
        permanent.add(sid)
    for sid in ids:
        visit(sid)
    return subtasks


def plan_subtasks(original_task, repo_map, *, model, lmstudio_url, call_timeout, max_subtasks, workdir):
    root = workdir.resolve()
    system = """Split the original task into 1..N small ordered subtasks for a simple coding agent.
Return ONLY JSON, no tools, no preamble, concise output:
{"subtasks":[{"id":1,"goal":"short","files":["relative/path"],"find":"optional literal","checks":["safe check"],"depends_on":[]}]}
Required per item: id + goal. Optional: files,find,scope,instructions,checks,depends_on.
Every subtask must make or verify a concrete change; no read-only/analyze-only tasks; verification-only work belongs in checks + final_checks.
Set change_required=true for each editing subtask. If true, REQUIRE concrete files + find + scope + instructions + checks.
One concern per subtask. No extra tests/docs/design/refactoring unless requested. No invented features.
Same-file edits sequential. Checks verify only this subtask. Dependencies refer to earlier ids.
Files are existing/likely workdir-relative paths. Safe checks only; no sudo/destructive actions."""
    user = json.dumps({"original_task": original_task, "repo_map": repo_map, "N": max_subtasks}, ensure_ascii=False)
    msg, meta = call_llm_text_hard(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        model,
        lmstudio_url,
        timeout=call_timeout,
    )
    if meta.get("finish_reason") == "length":
        raise ValueError("planner output truncated (finish_reason=length)")
    raw = _extract_json(msg.get("content") or "")
    return validate_subtasks(raw, root, max_subtasks)


def format_subtask(original_task, subtask):
    return f"""Original broad task (context only; do NOT do anything outside this subtask):
{original_task}

ONLY this subtask:
{subtask['goal']}

Scope: {subtask['scope']}
CHANGE REQUIRED: {str(bool(subtask.get('change_required'))).lower()}
Files to inspect/edit: {', '.join(subtask['files']) if subtask['files'] else '(discover minimally)'}
Find/search hint: {subtask['find'] or '(none)'}
Instructions: {subtask['instructions'] or '(none)'}
Subtask acceptance checks (dispatcher will run): {json.dumps(subtask['checks'])}

Rules:
- Complete only this subtask; no extra tests, docs, design, refactoring, cleanup, unrelated features.
- Make minimal correct code changes. Prefer replace_in_file for existing files; write_file only for new files.
- Use chunked read_file if needed. Read only relevant sections. Do not redo other subtasks.
- Leave unrelated files unchanged. Reply TASK COMPLETE only when this subtask is done; otherwise say what blocks it."""


def snapshot_tree(root: Path):
    root = root.resolve()
    snap = {}
    for p in root.rglob("*"):
        if not p.is_file() or p.is_symlink():
            continue
        try:
            rel = p.relative_to(root).as_posix()
        except ValueError:
            continue
        if any(part in SKIP_DIRS for part in Path(rel).parts):
            continue
        if SECRET_NAME_RE.search(p.name):
            continue
        try:
            snap[rel] = hashlib.sha1(p.read_bytes()).hexdigest()
        except OSError:
            pass
    return snap


def changed_between(before, after):
    keys = set(before) | set(after)
    return sorted(k for k in keys if before.get(k) != after.get(k))


def check_is_blocked(command: str):
    if autopilot.SUDO_RE.search(command) or autopilot.OPEN_RE.search(command) or autopilot.GUI_LAUNCH_RE.search(command):
        return "sudo/GUI command blocked"
    if re.search(r"\b(rm|mv|dd|mkfs|kill|pkill|chmod|chown|chgrp|shutdown|reboot|systemctl)\b", command, re.IGNORECASE):
        return "destructive/system command blocked"
    if re.search(r"(^|[;&|]\s*)service\s+\S+\s+\S+", command, re.IGNORECASE):
        return "destructive/system command blocked"
    if re.search(r"\bgit\s+(reset|checkout|clean|restore)\b", command, re.IGNORECASE):
        return "git destructive restore blocked"
    if re.search(r"\bgit\s+push\b(?=.*\s(?:--force|-f|--force-with-lease)\b)", command, re.IGNORECASE):
        return "git force-push blocked"
    if re.search(r"\bgit\s+commit\b(?=.*\s--amend\b)", command, re.IGNORECASE):
        return "git amend blocked"
    return None


def run_one_check(command, workdir, command_timeout):
    blocked = check_is_blocked(command)
    if blocked:
        return {"check": command, "ok": False, "output": "Error: " + blocked}
    result = execute_tool("run_command", {"command": command}, str(workdir), command_timeout)
    ok = isinstance(result, str) and result.startswith("Exit code: 0\n")
    return {"check": command, "ok": ok, "output": result[-2000:]}


def run_checks(checks, workdir, command_timeout, run_deadline=None):
    results = []
    for check in checks:
        remaining = None if run_deadline is None else run_deadline - time.monotonic()
        if remaining is not None and remaining <= 1:
            results.append({"check": check, "ok": False, "output": "skipped: run time budget"})
            continue
        timeout = command_timeout if remaining is None else max(1, min(command_timeout, int(remaining)))
        results.append(run_one_check(check, workdir, timeout))
    return results


def _new_state(original_task, tasks_file, workdir, subtasks):
    return {
        "original_task": original_task,
        "tasks_file": str(tasks_file),
        "workdir": str(workdir),
        "created_at": datetime.now().isoformat(),
        "in_progress": None,
        "subtasks": [{**s, "status": "pending", "result": None, "checks_output": [], "failure_reason": None} for s in subtasks],
    }


def run_split_task(
    original_task: str,
    *,
    workdir: Path,
    run_dir: Path,
    subtasks=None,
    final_checks=None,
    model=autopilot.DEFAULT_MODEL,
    lmstudio_url=autopilot.DEFAULT_LMSTUDIO_URL,
    max_subtasks=8,
    subtask_max_iterations=12,
    subtask_timeout=300,
    call_timeout=120,
    run_timeout=1800,
    command_timeout=60,
    resume=False,
):
    workdir = Path(workdir).expanduser().resolve()
    run_dir = Path(run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "split_run_state.json"
    run_deadline = time.monotonic() + max(1, int(run_timeout)) if run_timeout and run_timeout > 0 else None

    if resume and state_path.exists():
        state = json.loads(state_path.read_text())
        original_task = original_task or state.get("original_task", "")
        subtasks_state = state["subtasks"]
        if final_checks is None:
            final_checks = state.get("final_checks", [])
    else:
        if subtasks is None:
            repo_map = scout_repo(workdir, original_task, max_files=80, max_snippets=12)
            _atomic_write_json(run_dir / "repo_map.json", repo_map)
            subtasks = plan_subtasks(
                original_task,
                repo_map,
                model=model,
                lmstudio_url=lmstudio_url,
                call_timeout=call_timeout,
                max_subtasks=max_subtasks,
                workdir=workdir,
            )
        else:
            subtasks = validate_subtasks(subtasks, workdir, max_subtasks)
        state = _new_state(original_task, run_dir / "original_task.txt", workdir, subtasks)
        subtasks_state = state["subtasks"]
        _atomic_write_json(state_path, state)

    final_checks = list(final_checks or [])
    if not all(isinstance(check, str) and check.strip() for check in final_checks):
        raise ValueError("final_checks must be a list of non-empty strings")
    for check in final_checks:
        if blocked := check_is_blocked(check):
            raise ValueError(f"final check blocked ({blocked}): {check}")
    state["final_checks"] = final_checks

    logs_dir = run_dir / "logs"; logs_dir.mkdir(exist_ok=True)
    results_dir = run_dir / "results"; results_dir.mkdir(exist_ok=True)
    _atomic_write_json(run_dir / "plan.json", {"original_task": original_task, "subtasks": [{k:v for k,v in s.items() if k not in ("status","result","checks_output","failure_reason")} for s in subtasks_state]})

    def checkpoint():
        _atomic_write_json(state_path, state)

    checkpoint()

    # Hard per-call + retry bounding + dispatcher-only command guardrails.
    autopilot.call_llm = call_llm_hard
    autopilot.execute_tool = checked_execute_tool
    try:
        for sub in subtasks_state:
            if sub.get("status") == "done":
                continue
            if resume and sub.get("status") in (None, "pending") and state.get("in_progress") == sub["id"]:
                sub["status"] = "pending"
            # Retry failed / interrupted / pending. Never redo done.
            if run_deadline and time.monotonic() >= run_deadline:
                sub["status"] = "skipped"; sub["failure_reason"] = "run time budget"; checkpoint(); continue

            blocked_by = [dep for dep in sub.get("depends_on", []) if subtasks_state[dep - 1].get("status") != "done"]
            if blocked_by:
                sub["status"] = "skipped"; sub["failure_reason"] = f"blocked by {blocked_by}"; checkpoint(); continue

            sub["status"] = "running"; sub["failure_reason"] = None
            state["in_progress"] = sub["id"]; checkpoint()

            before = snapshot_tree(workdir)
            task_id = f"{sub['id']:03d}"
            log_path = logs_dir / f"subtask_{task_id}.log"
            allowed_files = list(sub.get("files") or [])

            remaining_global = None if run_deadline is None else max(1, int(run_deadline - time.monotonic()))
            per_task_timeout = max(1, int(subtask_timeout))
            if remaining_global is not None:
                per_task_timeout = min(per_task_timeout, remaining_global)
            per_call_timeout = max(1, int(call_timeout))
            per_task_max_iterations = max(1, int(subtask_max_iterations))
            per_command_timeout = max(1, int(command_timeout))

            success = False; output = ""; duration = 0
            failure_reason = None
            try:
                success, output, duration = run_task(
                    format_subtask(original_task, sub),
                    model,
                    str(workdir),
                    lmstudio_url,
                    max_iterations=per_task_max_iterations,
                    task_timeout=per_task_timeout,
                    call_timeout=per_call_timeout,
                    max_call_retries=0,
                    command_timeout=per_command_timeout,
                    log_path=log_path,
                    prior_log="",
                    # autopilot.run_task uses wall-clock deadlines; dispatcher clamps
                    # per-part task_timeout to monotonic remaining global budget instead.
                    deadline=None,
                )
            except Exception as e:
                success = False; output = str(e); duration = 0; failure_reason = f"exception: {e}"
                log_path.write_text((log_path.read_text() if log_path.exists() else "") + f"\n[error] {e}\n")

            after = snapshot_tree(workdir)
            changed_files = changed_between(before, after)
            if allowed_files:
                allowed = set(allowed_files)
                out_of_scope = [p for p in changed_files if p not in allowed]
            else:
                out_of_scope = changed_files
            scope_ok = not out_of_scope
            if not scope_ok:
                failure_reason = (failure_reason + "; " if failure_reason else "") + f"out_of_scope_changes={out_of_scope}"

            checks_output = run_checks(sub.get("checks", []), workdir, per_command_timeout, run_deadline)
            checks_ok = all(c["ok"] for c in checks_output)
            if not checks_ok:
                bad = [c for c in checks_output if not c["ok"]]
                failure_reason = (failure_reason + "; " if failure_reason else "") + "checks_failed=" + json.dumps(bad)[:1000]
            if not success:
                failure_reason = (failure_reason + "; " if failure_reason else "") + "model_did_not_finish_or_truncated"
            change_required = bool(sub.get("change_required"))
            changes_ok = not change_required or bool(changed_files)
            if change_required and not changed_files:
                failure_reason = (failure_reason + "; " if failure_reason else "") + "no_changes"

            sub_success = bool(success and checks_ok and scope_ok and changes_ok)
            sub["status"] = "done" if sub_success else "failed"
            sub["result"] = {
                "success": sub_success,
                "model_success": success,
                "duration": round(duration, 1),
                "output_tail": output[-1000:],
                "changed_files": changed_files,
                "out_of_scope_changes": out_of_scope,
                "checks_ok": checks_ok,
                "change_required": change_required,
                "changes_ok": changes_ok,
                "log_file": str(log_path),
            }
            sub["checks_output"] = checks_output
            sub["failure_reason"] = None if sub_success else (failure_reason or "unknown")
            state["in_progress"] = None; checkpoint()
            _atomic_write_json(results_dir / f"subtask_{task_id}.json", sub)
    finally:
        autopilot.call_llm = _ORIGINAL_CALL_LLM
        autopilot.execute_tool = _ORIGINAL_EXECUTE_TOOL
        state["in_progress"] = None; checkpoint()

    required_done = all(s.get("status") == "done" for s in subtasks_state if s.get("id"))
    no_failed_or_skipped = not any(s.get("status") in ("failed", "skipped") for s in subtasks_state)
    required_done = required_done and no_failed_or_skipped

    final_checks_list = list(state.get("final_checks", []))
    final_checks_output = []
    final_checks_ok = True
    if required_done and final_checks_list:
        per_command_timeout = max(1, int(command_timeout))
        final_checks_output = run_checks(final_checks_list, workdir, per_command_timeout, run_deadline)
        final_checks_ok = all(check["ok"] for check in final_checks_output)
    elif final_checks_list:
        final_checks_output = [{"check": check, "ok": False, "output": "skipped: subtasks not all done"} for check in final_checks_list]
        final_checks_ok = False

    state["final_checks_output"] = final_checks_output; checkpoint()
    overall_success = required_done and final_checks_ok
    return {"success": overall_success, "run_dir": str(run_dir), "subtasks": subtasks_state, "checks_output": final_checks_output}


def main():
    p = argparse.ArgumentParser(description="Minimal scout→split→scoped patch workers→verify dispatcher")
    p.add_argument("task", help="Broad original task (or empty with --resume)")
    p.add_argument("--workdir", default=".")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--subtasks-json", help="Skip planner; JSON list or {'subtasks':[...]}")
    p.add_argument("--model", default=autopilot.DEFAULT_MODEL)
    p.add_argument("--lmstudio-url", default=autopilot.DEFAULT_LMSTUDIO_URL)
    p.add_argument("--max-subtasks", type=int, default=8)
    p.add_argument("--subtask-max-iterations", type=int, default=12)
    p.add_argument("--subtask-timeout", type=int, default=300)
    p.add_argument("--call-timeout", type=int, default=120)
    p.add_argument("--run-timeout", type=int, default=1800)
    p.add_argument("--command-timeout", type=int, default=60)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    subtasks = None
    final_checks = None
    if args.subtasks_json:
        raw = json.loads(Path(args.subtasks_json).read_text())
        if isinstance(raw, dict):
            subtasks = raw.get("subtasks", raw)
            final_checks = raw.get("final_checks")
        else:
            subtasks = raw

    result = run_split_task(
        args.task,
        workdir=Path(args.workdir),
        run_dir=Path(args.run_dir),
        subtasks=subtasks,
        final_checks=final_checks,
        model=args.model,
        lmstudio_url=args.lmstudio_url,
        max_subtasks=max(1, args.max_subtasks),
        subtask_max_iterations=max(1, args.subtask_max_iterations),
        subtask_timeout=max(1, args.subtask_timeout),
        call_timeout=max(1, args.call_timeout),
        run_timeout=max(1, args.run_timeout),
        command_timeout=max(1, args.command_timeout),
        resume=args.resume,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
