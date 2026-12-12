from pathlib import Path
import os
import stat
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from glm_tools import LocalTools, TOOL_DEFINITIONS


class LocalToolsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.approvals = []
        self.tools = LocalTools(self.root, approve=lambda name, args: self.approvals.append((name, args)) or True)

    def tearDown(self):
        self.temp.cleanup()

    def test_read_list_and_scoped_paths(self):
        (self.root / "MixedCase.txt").write_text("AbCdEF", encoding="utf8")
        result = self.tools.execute("read_file", {"path": "MixedCase.txt", "max_chars": 4})
        self.assertEqual(result["content"], "AbCd")
        self.assertTrue(result["truncated"])
        self.assertEqual(self.tools.execute("list_files", {})["entries"][0]["name"], "MixedCase.txt")
        self.assertFalse(self.tools.execute("read_file", {"path": "../outside.txt"})["ok"])
        (self.root / "outside").symlink_to(self.root.parent)
        self.assertFalse(self.tools.execute("list_files", {"path": "outside"})["ok"])
        self.assertEqual(self.approvals, [])

    def test_validation_rejects_types_unknown_keys_and_tools(self):
        cases = [("read_file", {"path": "x", "other": 1}), ("list_files", {"limit": True}),
                 ("run_command", {"argv": "echo hi"}), ("run_command", {"argv": []}),
                 ("run_command", {"argv": ["echo"], "timeout": float("nan")}),
                 ("write_file", {"path": "x", "content": 2}), ("missing", {})]
        for name, arguments in cases:
            with self.subTest(name=name, arguments=arguments):
                self.assertFalse(self.tools.execute(name, arguments)["ok"])
        self.assertEqual(self.approvals, [])

    def test_write_requires_approval_and_explicit_overwrite(self):
        denied = LocalTools(self.root)
        self.assertTrue(denied.execute("write_file", {"path": "a.txt", "content": "Hi"})["denied"])
        self.assertFalse((self.root / "a.txt").exists())
        self.assertTrue(self.tools.execute("write_file", {"path": "sub/a.txt", "content": "Hi"})["ok"])
        self.assertFalse(self.tools.execute("write_file", {"path": "sub/a.txt", "content": "Bye"})["ok"])
        self.assertTrue(self.tools.execute("write_file", {"path": "sub/a.txt", "content": "Bye", "overwrite": True})["ok"])
        self.assertEqual((self.root / "sub/a.txt").read_text(), "Bye")

    def test_full_access_reads_writes_and_lists_outside_workdir_without_approval(self):
        workspace = self.root / "workspace"
        workspace.mkdir()
        approval = Mock(side_effect=AssertionError("Full access must never ask for approval"))
        tools = LocalTools(workspace, approve=approval, full_access=True)
        target = self.root / "outside" / "file.txt"
        result = tools.execute("write_file", {"path": str(target), "content": "Hello"})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["path"], str(target.resolve()))
        result = tools.execute("read_file", {"path": "../outside/file.txt", "max_chars": 3})
        self.assertEqual(result["content"], "Hel")
        self.assertTrue(result["truncated"])
        self.assertEqual(result["path"], str(target.resolve()))
        result = tools.execute("list_files", {"path": str(target.parent)})
        self.assertEqual(result["path"], str(target.parent.resolve()))
        self.assertEqual(result["entries"], [{"name": "file.txt", "type": "file"}])
        self.assertFalse(tools.execute("write_file", {"path": str(target), "content": "no"})["ok"])
        target.chmod(0o640)
        self.assertTrue(tools.execute("write_file", {"path": str(target), "content": "Updated", "overwrite": True})["ok"])
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)
        local = tools.execute("write_file", {"path": "inside.txt", "content": "local"})
        self.assertEqual(local["path"], "inside.txt")
        self.assertEqual((workspace / "inside.txt").read_text(), "local")
        approval.assert_not_called()
        # The default remains scoped even when a permissive callback is supplied.
        self.assertFalse(LocalTools(workspace, approve=approval).execute("read_file", {"path": str(target)})["ok"])
        approval.assert_not_called()

    def test_full_access_home_expansion_and_safe_command(self):
        approval = Mock(side_effect=AssertionError("Approval callback called"))
        tools = LocalTools(self.root, approve=approval, full_access=True)
        with patch("glm_tools.Path.expanduser", return_value=self.root / "home-file.txt") as expand:
            result = tools.execute("write_file", {"path": "~/home-file.txt", "content": "home"})
        self.assertTrue(result["ok"], result)
        self.assertTrue(expand.called)
        self.assertEqual((self.root / "home-file.txt").read_text(), "home")
        result = tools.execute("run_command", {"argv": ["/usr/bin/printf", "%s", "safe; no shell"]})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["stdout"], "safe; no shell")
        invalid = tools.execute("run_command", {"argv": ["printf"], "timeout": float("nan")})
        self.assertFalse(invalid["ok"])
        approval.assert_not_called()

    def test_full_access_definitions_are_independent_and_accurate(self):
        full = LocalTools(self.root, full_access=True)
        default = LocalTools(self.root)
        self.assertEqual(default.definitions, TOOL_DEFINITIONS)
        descriptions = {item["function"]["name"]: item["function"]["description"] for item in full.definitions}
        self.assertIn("without approval prompts", descriptions["run_command"])
        self.assertNotIn("inside the working directory", descriptions["read_file"])
        full.definitions[0]["function"]["parameters"]["properties"]["path"]["description"] = "changed"
        self.assertEqual(default.definitions, TOOL_DEFINITIONS)

    def test_command_preserves_case_cwd_stderr_exit_and_no_shell(self):
        arg = "MixedCase; touch SHOULD_NOT_EXIST"
        code = "import os,sys; print(os.getcwd()); print(sys.argv[1]); print('Failure',file=sys.stderr); sys.exit(7)"
        result = self.tools.execute("run_command", {"argv": [sys.executable, "-c", code, arg]})
        self.assertFalse(result["ok"])
        self.assertEqual(result["returncode"], 7)
        self.assertIn(str(self.root.resolve()), result["stdout"])
        self.assertIn(arg, result["stdout"])
        self.assertEqual(result["stderr"], "Failure\n")
        self.assertFalse((self.root / "SHOULD_NOT_EXIST").exists())

    def test_nonregular_files_are_rejected_and_bad_unicode_preserves_existing(self):
        fifo = self.root / "pipe"
        os.mkfifo(fifo)
        self.assertFalse(self.tools.execute("read_file", {"path": "pipe"})["ok"])
        self.assertFalse(self.tools.execute("write_file", {"path": "pipe", "content": "x", "overwrite": True})["ok"])
        existing = self.root / "existing.txt"
        existing.write_text("original")
        result = self.tools.execute("write_file", {"path": "existing.txt", "content": "\ud800", "overwrite": True})
        self.assertFalse(result["ok"])
        self.assertEqual(existing.read_text(), "original")
        existing.chmod(0o640)
        result = self.tools.execute("write_file", {"path": "existing.txt", "content": "updated", "overwrite": True})
        self.assertTrue(result["ok"])
        self.assertEqual(existing.read_text(), "updated")
        self.assertEqual(stat.S_IMODE(existing.stat().st_mode), 0o640)

    def test_command_timeout_and_bounded_both_outputs(self):
        code = "import sys; print('x'*50000); print('y'*50000,file=sys.stderr)"
        result = self.tools.execute("run_command", {"argv": [sys.executable, "-c", code]})
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["stdout"]), 16000)
        self.assertEqual(len(result["stderr"]), 16000)
        self.assertTrue(result["stdout_truncated"] and result["stderr_truncated"])
        started = time.monotonic()
        result = self.tools.execute("run_command", {"argv": [sys.executable, "-c", "import time; print('ready',flush=True); time.sleep(5)"], "timeout": 0.2})
        self.assertTrue(result["timed_out"])
        self.assertFalse(result["ok"])
        self.assertIn("ready", result["stdout"])
        self.assertLess(time.monotonic() - started, 2)

    def test_timeout_stops_child_process_group(self):
        child = "import time; from pathlib import Path; time.sleep(.6); Path('child-ran').write_text('bad')"
        parent = "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',{}]); time.sleep(5)".format(repr(child))
        result = self.tools.execute("run_command", {"argv": [sys.executable, "-c", parent], "timeout": 0.15})
        self.assertTrue(result["timed_out"])
        time.sleep(0.65)
        self.assertFalse((self.root / "child-ran").exists())


if __name__ == "__main__":
    unittest.main()
