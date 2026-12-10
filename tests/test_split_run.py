import json
import tempfile
import time
import unittest
from pathlib import Path

import autopilot as autopilot
import split_run as sr


class ReplaceInFileTests(unittest.TestCase):
    def test_unique_exact_replacement_and_workdir_confinement(self):
        root = Path(tempfile.mkdtemp())
        target = root / "x.txt"
        target.write_text("one two one\n")

        result = autopilot.replace_in_file("x.txt", "two", "three", root)
        self.assertTrue(result.startswith("File edited"), result)
        self.assertEqual(target.read_text(), "one three one\n")
        self.assertIn("occurs 2", autopilot.replace_in_file("x.txt", "one", "x", root))
        self.assertIn("occurs 0", autopilot.replace_in_file("x.txt", "nope", "x", root))
        self.assertIn("must not be empty", autopilot.replace_in_file("x.txt", "", "x", root))
        self.assertIn("identical", autopilot.replace_in_file("x.txt", "three", "three", root))
        self.assertIn("outside workdir", autopilot.replace_in_file("../x", "a", "b", root))

    def test_rejects_symlink_escape(self):
        root = Path(tempfile.mkdtemp())
        outside = root.parent / "outside-split-test.txt"
        outside.write_text("secret")
        link = root / "link.txt"
        link.symlink_to(outside)
        result = autopilot.replace_in_file("link.txt", "secret", "x", root)
        self.assertTrue("outside workdir" in result or "symlink" in result, result)


class SplitRunTests(unittest.TestCase):
    def _scenario(self, fake_run, subtasks, final_checks=None):
        tmp = Path(tempfile.mkdtemp())
        work = tmp / "work"; work.mkdir()
        run = tmp / "run"
        (work / "a.txt").write_text("old")
        (work / "b.txt").write_text("other")
        original_run = sr.run_task
        sr.run_task = fake_run
        try:
            result = sr.run_split_task(
                "broad test", workdir=work, run_dir=run, subtasks=subtasks,
                final_checks=final_checks, max_subtasks=8, subtask_max_iterations=3,
                subtask_timeout=30, call_timeout=1, run_timeout=60, command_timeout=5,
            )
        finally:
            sr.run_task = original_run
        state = json.loads((run / "split_run_state.json").read_text())
        return result, work, run, state

    def test_scope_checks_checkpoint_success_and_final_checks(self):
        def edit_a(task_text, model, workdir, url, **kwargs):
            (Path(workdir) / "a.txt").write_text("new")
            kwargs["log_path"].write_text("[assistant] TASK COMPLETE\n")
            return True, "TASK COMPLETE", 1.0

        result, work, run, state = self._scenario(
            edit_a,
            [{"id": 1, "goal": "edit a only", "files": ["a.txt"], "checks": ["grep -q new a.txt"]}],
            ["test -f b.txt"],
        )
        self.assertTrue(result["success"], result)
        self.assertEqual((work / "a.txt").read_text(), "new")
        self.assertTrue(all(c["ok"] for c in result["checks_output"]))
        self.assertEqual(state["subtasks"][0]["status"], "done")
        self.assertIsNone(state["in_progress"])
        self.assertTrue((run / "results" / "subtask_001.json").exists())
        self.assertTrue((run / "logs" / "subtask_001.log").exists())
        self.assertEqual(state["subtasks"][0]["failure_reason"], None)

    def test_out_of_scope_and_failed_checks_do_not_report_success(self):
        def edit_a_and_b(task_text, model, workdir, url, **kwargs):
            root = Path(workdir); (root / "a.txt").write_text("new"); (root / "b.txt").write_text("changed")
            return True, "TASK COMPLETE", 1.0

        result, _, _, _ = self._scenario(edit_a_and_b, [{"id": 1, "goal": "x", "files": ["a.txt"], "checks": []}])
        self.assertFalse(result["success"])
        self.assertTrue(result["subtasks"][0]["failure_reason"].startswith("out_of_scope_changes="))

        def edit_a(task_text, model, workdir, url, **kwargs):
            (Path(workdir) / "a.txt").write_text("new"); return True, "TASK COMPLETE", 1.0

        result, _, _, _ = self._scenario(edit_a, [{"id": 1, "goal": "x", "files": ["a.txt"], "checks": ["grep -q nope a.txt"]}])
        self.assertFalse(result["success"])
        self.assertIn("checks_failed=", result["subtasks"][0]["failure_reason"])

    def test_worker_run_command_applies_dispatcher_guardrails(self):
        original = sr._ORIGINAL_EXECUTE_TOOL
        called = []
        try:
            sr._ORIGINAL_EXECUTE_TOOL = lambda *a, **kw: called.append(a) or "ran"
            blocked = [
                "systemctl daemon-reload", "sudo true", "git checkout main", "git reset --hard",
                "git clean -fd", "rm -rf x", "mv a b", "kill 1", "git push --force",
            ]
            for command in blocked:
                result = sr.checked_execute_tool("run_command", {"command": command}, ".", 1)
                self.assertIn("Error", result, command); self.assertIn("not run", result, command)
            self.assertEqual(called, [])
            allowed = sr.checked_execute_tool(
                "run_command", {"command": "git diff --check"}, ".", 1,
            )
            self.assertEqual(allowed, "ran")
            self.assertEqual(len(called), 1)
        finally:
            sr._ORIGINAL_EXECUTE_TOOL = original

    def test_check_filter_allows_systemd_analyze_service_files_but_blocks_service_command(self):
        self.assertIsNone(sr.check_is_blocked("systemd-analyze verify systemd/mavora.service"))
        self.assertIsNone(sr.check_is_blocked("git diff --check"))
        self.assertEqual(sr.check_is_blocked("systemctl restart mavora"), "destructive/system command blocked")
        self.assertEqual(sr.check_is_blocked("service mavora restart"), "destructive/system command blocked")

    def test_change_required_needs_concrete_scope_and_actual_changes(self):
        root = Path(tempfile.mkdtemp())
        valid = {
            "id": 1, "goal": "Implement input validation", "files": ["a.txt"],
            "find": "old", "scope": "only this endpoint", "instructions": "replace old with new",
            "checks": ["true"], "change_required": True,
        }
        self.assertEqual(sr.validate_subtasks([valid], root, 8)[0]["change_required"], True)

        for field in ("files", "find", "scope", "instructions", "checks"):
            item = dict(valid); item[field] = [] if field in ("files", "checks") else ""
            with self.assertRaises(ValueError, msg=field):
                sr.validate_subtasks([item], root, 8)

        for read_only_goal in ("Read the code", "Analyze HTTP endpoints", "Review auth", "Verify input", "Check tests"):
            item = dict(valid); item["goal"] = read_only_goal
            with self.assertRaises(ValueError, msg=read_only_goal):
                sr.validate_subtasks([item], root, 8)

        def noop(task_text, model, workdir, url, **kwargs):
            return True, "TASK COMPLETE", 1.0

        result, _, _, _ = self._scenario(noop, [valid])
        self.assertFalse(result["success"]); self.assertIn("no_changes", result["subtasks"][0]["failure_reason"])
        self.assertFalse(result["subtasks"][0]["result"]["changes_ok"])

    def test_no_finish_and_truncated_are_failed_not_success(self):
        def no_finish(task_text, model, workdir, url, **kwargs):
            return False, "truncated", 1.0

        result, _, _, _ = self._scenario(no_finish, [{"id": 1, "goal": "x", "files": [], "checks": ["true"]}])
        self.assertFalse(result["success"])
        self.assertIn("model_did_not_finish_or_truncated", result["subtasks"][0]["failure_reason"])

    def test_dependencies_and_independent_work(self):
        def noop(task_text, model, workdir, url, **kwargs):
            return True, "TASK COMPLETE", 0.1

        result, _, _, _ = self._scenario(noop, [
            {"id": 1, "goal": "first", "files": [], "checks": []},
            {"id": 2, "goal": "second", "files": [], "checks": [], "depends_on": [1]},
            {"id": 3, "goal": "third", "files": [], "checks": [], "depends_on": [2]},
        ])
        self.assertTrue(result["success"])
        self.assertEqual([s["status"] for s in result["subtasks"]], ["done"] * 3)

        with self.assertRaises(ValueError):
            sr.validate_subtasks([
                {"id": 1, "goal": "x", "files": [], "checks": [], "depends_on": [2]},
                {"id": 2, "goal": "y", "files": [], "checks": []},
            ], Path(tempfile.mkdtemp()), 8)

    def test_validate_rejects_unsafe_paths_and_checks(self):
        root = Path(tempfile.mkdtemp())
        with self.assertRaises(ValueError):
            sr.validate_subtasks([{"id": 1, "goal": "x", "files": ["../x"], "checks": []}], root, 8)
        with self.assertRaises(ValueError):
            sr.validate_subtasks([{"id": 1, "goal": "x", "files": [], "checks": ["sudo true"]}], root, 8)
        with self.assertRaises(ValueError):
            sr.validate_subtasks([{"id": 1, "goal": "x", "files": [], "checks": []}] * 9, root, 8)

    def test_planner_strict_json_and_schema(self):
        original = sr.call_llm_text_hard
        root = Path(tempfile.mkdtemp())
        try:
            sr.call_llm_text_hard = lambda *a, **kw: (
                {"role": "assistant", "content": json.dumps({"subtasks": [
                    {"id": 1, "goal": "x", "files": ["a.txt"], "checks": ["true"], "depends_on": []}
                ]})},
                {"finish_reason": "stop"},
            )
            planned = sr.plan_subtasks("x", {}, model="m", lmstudio_url="x", call_timeout=1, max_subtasks=8, workdir=root)
            self.assertEqual(planned[0]["goal"], "x")
        finally:
            sr.call_llm_text_hard = original

    def test_scout_filters_and_redacts_secrets(self):
        root = Path(tempfile.mkdtemp())
        (root / "README.md").write_text("password = SUPERSECRET\nhello dispatcher\n")
        (root / ".env").write_text("password=x")
        (root / "auth_config.yaml").write_text("pass:x")
        repo = sr.scout_repo(root, "dispatcher")
        names = {f["path"] for f in repo["files"]}
        self.assertNotIn(".env", names); self.assertNotIn("auth_config.yaml", names)
        serialized = json.dumps(repo); self.assertNotIn("SUPERSECRET", serialized)

    def test_hard_call_timeout_forces_no_retries_and_restores(self):
        original = sr._ORIGINAL_CALL_LLM
        calls = {"n": 0}
        def slow(*args, **kwargs):
            calls["n"] += 1; time.sleep(5); return ({"role": "assistant", "content": ""}, {})
        try:
            sr._ORIGINAL_CALL_LLM = slow
            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                sr.call_llm_hard([], "m", "x", timeout=1, retries=2)
            self.assertLess(time.monotonic() - started, 3)
            self.assertEqual(calls["n"], 1)
            sr._ORIGINAL_CALL_LLM = lambda *a, **kw: ({"role": "assistant", "content": ""}, {})
            sr.call_llm_hard([], "m", "x", timeout=1)
        finally:
            sr._ORIGINAL_CALL_LLM = original


if __name__ == "__main__":
    unittest.main()
