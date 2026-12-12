from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from glm_sandbox import (DEFAULT_IMAGE, HOLDER, MODULE_DIR, OWNER, OWNER_LABEL,
                         PINNED_PYTHON_DIGEST,
                         SESSION_LABEL, SandboxError, SandboxTools, _bounded_process)


class SandboxToolsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.tools = SandboxTools(self.root / "workspace")

    def container(self):
        self.tools._image_id = "sha256:test-image"
        self.tools.container_id = "a" * 64
        self.tools._attempted_create = True
        return {
            "Id": self.tools.container_id, "Name": "/" + self.tools.container_name,
            "Image": self.tools._image_id, "State": {"Running": True},
            "Config": {"Image": DEFAULT_IMAGE, "User": "0:0", "WorkingDir": "/workspace",
                       "Entrypoint": ["/usr/local/bin/python"], "Cmd": HOLDER,
                       "Labels": {OWNER_LABEL: OWNER, SESSION_LABEL: self.tools.session_id}},
            "HostConfig": {"NetworkMode": "none", "Privileged": False, "CapDrop": ["ALL"],
                           "SecurityOpt": ["no-new-privileges"], "PidsLimit": 128,
                           "Memory": 1024 ** 3, "NanoCpus": 2_000_000_000,
                           "Init": True, "IpcMode": "private"},
            "Mounts": [
                {"Type": "bind", "Source": str(source), "Destination": destination,
                 "RW": writable, "Propagation": "rprivate"}
                for source, destination, writable in (
                    (self.tools.workdir, "/workspace", True),
                    (MODULE_DIR / "glm_tools.py", "/opt/glm-tools/glm_tools.py", False),
                    (MODULE_DIR / "glm_tool_worker.py", "/opt/glm-tools/glm_tool_worker.py", False),
                )
            ],
        }

    def test_constructor_and_descriptions_are_offline(self):
        with patch("glm_sandbox._bounded_process", side_effect=AssertionError("Unexpected Docker call")):
            tools = SandboxTools(self.root / "not-created")
            self.assertFalse(tools.workdir.exists())
            tools.close()
            descriptions = {item["function"]["name"]: item["function"]["description"] for item in tools.definitions}
            self.assertIn("Linux sandbox", descriptions["run_command"])
            self.assertIn("Network is disabled", descriptions["run_command"])

    def test_cached_image_must_match_pinned_id_and_repository_digest(self):
        for image in (
            {"Id": DEFAULT_IMAGE, "Os": "linux", "RepoDigests": ["python@sha256:wrong"]},
            {"Id": "sha256:wrong", "Os": "linux", "RepoDigests": [PINNED_PYTHON_DIGEST]},
        ):
            with self.subTest(image=image), patch.object(self.tools, "_call", return_value=subprocess.CompletedProcess(
                [], 0, json.dumps([image]).encode(), b"")) as docker:
                with self.assertRaisesRegex(SandboxError, "pinned Python sandbox image"):
                    self.tools.prepare()
                self.assertEqual(docker.call_count, 1)
                self.assertEqual(docker.call_args.args[0], ["image", "inspect", DEFAULT_IMAGE])

    def test_host_source_home_and_docker_control_paths_are_rejected(self):
        for directory in (MODULE_DIR, MODULE_DIR.parent, Path.home(), Path.home() / ".docker",
                          Path.home() / ".docker" / "contexts"):
            with self.subTest(directory=directory), self.assertRaises(SandboxError):
                SandboxTools(directory)

    def test_rejected_docker_binary_is_never_cached_or_executed(self):
        with patch("glm_sandbox.shutil.which", return_value=str(self.tools.workdir / "docker")), \
             patch("glm_sandbox._bounded_process") as run:
            for _ in range(2):
                with self.assertRaisesRegex(SandboxError, "executable"):
                    self.tools._call(["info"])
            run.assert_not_called()
            self.assertIsNone(self.tools._docker_binary)

    def test_validation_and_backend_failure_never_fall_back_to_host_tools(self):
        target = self.root / "outside.txt"
        with patch.object(self.tools, "prepare", side_effect=SandboxError("Docker unavailable")) as prepare, \
             patch("glm_tools._run_argv", side_effect=AssertionError("Host command fallback")):
            self.assertFalse(self.tools.execute("run_command", {"argv": []})["ok"])
            prepare.assert_not_called()
            result = self.tools.execute("write_file", {"path": str(target), "content": "must stay isolated"})
            self.assertFalse(result["ok"])
            self.assertIn("Docker unavailable", result["error"])
        self.assertFalse(target.exists())

    def test_web_adapter_remains_host_broker_without_docker(self):
        with patch.object(self.tools, "prepare", side_effect=AssertionError("Web must not start Docker")), \
             patch("glm_web.web_fetch", return_value={"ok": True, "text": "example"}) as fetch:
            self.assertTrue(self.tools.execute("web_fetch", {"url": "https://example.com"})["ok"])
        fetch.assert_called_once_with("https://example.com", max_chars=4000)

    def test_config_verification_rejects_network_extra_mount_and_writable_worker(self):
        container = self.container()
        self.tools._verify(container)
        changed = []
        network = deepcopy(container)
        network["HostConfig"]["NetworkMode"] = "host"
        changed.append(network)
        mount = deepcopy(container)
        mount["Mounts"].append({"Destination": "/host", "Source": str(Path.home()), "RW": True})
        changed.append(mount)
        worker = deepcopy(container)
        worker["Mounts"][1]["RW"] = True
        changed.append(worker)
        for metadata in changed:
            with self.subTest(metadata=metadata), self.assertRaisesRegex(SandboxError, "configuration"):
                self.tools._verify(metadata)

    def test_close_refuses_foreign_container_and_never_removes_it(self):
        container = self.container()
        container["Config"]["Labels"][SESSION_LABEL] = "another-session"
        with patch.object(self.tools, "_inspect", return_value=container), patch.object(self.tools, "_call") as call:
            with self.assertRaisesRegex(SandboxError, "ownership"):
                self.tools.close()
        call.assert_not_called()

    def test_failed_cleanup_blocks_reuse_until_confirmed_removal(self):
        self.container()
        with patch.object(self.tools, "_inspect", side_effect=SandboxError("Docker unavailable")), \
             patch.object(self.tools, "_call") as call:
            with self.assertRaises(SandboxError):
                self.tools.close()
            self.assertTrue(self.tools._reset_required)
            with self.assertRaises(SandboxError):
                self.tools.prepare()
            call.assert_not_called()
        with patch.object(self.tools, "_inspect", return_value=None):
            self.tools.close()
        self.assertFalse(self.tools._reset_required)
        self.assertIsNone(self.tools.container_id)

    def test_invalid_worker_output_and_timeout_require_container_removal(self):
        for output in (b"not json", json.dumps({"ok": False, "timed_out": True}).encode()):
            with self.subTest(output=output), patch.object(self.tools, "prepare"), \
                 patch.object(self.tools, "_call", return_value=subprocess.CompletedProcess([], 0, output, b"")), \
                 patch.object(self.tools, "close") as close:
                self.assertFalse(self.tools.execute("run_command", {"argv": ["printf", "safe"]})["ok"])
                close.assert_called_once()

    def test_docker_cli_output_and_time_are_bounded(self):
        with self.assertRaisesRegex(SandboxError, "output limit"):
            _bounded_process([sys.executable, "-c", "print('x' * 10000)"], output_limit=100)
        with self.assertRaisesRegex(SandboxError, "time limit"):
            _bounded_process([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.1)


if __name__ == "__main__":
    unittest.main()
