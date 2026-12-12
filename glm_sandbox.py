"""Persistent Docker tool workspace; no host execution fallback."""

from copy import deepcopy
import csv
import io
import json
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import time
import uuid

from glm_tools import TOOL_DEFINITIONS, _stop_process_group, _validate


PINNED_PYTHON_DIGEST = "python@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1"
# Docker Desktop can retain the pinned image by ID while its name lookup fails.
# Use the immutable local ID and verify that it still belongs to the pinned repo digest.
DEFAULT_IMAGE = "sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1"
DOCKER_CONTEXT = "desktop-linux"
OWNER_LABEL = "com.glm-harness.owner"
SESSION_LABEL = "com.glm-harness.session"
OWNER = "local-tool-sandbox"
MODULE_DIR = Path(__file__).resolve().parent
MAX_REQUEST_BYTES = 1024 * 1024
MAX_RESPONSE_BYTES = 256 * 1024
HOLDER = ["-I", "-c", "import time; time.sleep(2147483647)"]
CONTAINER_PATH = "/usr/local/bin:/usr/bin:/bin"
FILE_AND_COMMAND_TOOLS = {"list_files", "read_file", "write_file", "run_command"}


class SandboxError(RuntimeError):
    """The isolated backend is unavailable or cannot be safely reused."""


def _bounded_process(command, input_data=None, timeout=20, output_limit=MAX_RESPONSE_BYTES):
    """Bound both Docker CLI pipes and deadline, including stdin backpressure."""
    environment = {"PATH": os.defpath, "HOME": str(Path.home()), "LANG": "C.UTF-8"}
    process = subprocess.Popen(command, stdin=subprocess.PIPE if input_data is not None else subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=environment,
                               start_new_session=True)
    captured = {"stdout": bytearray(), "stderr": bytearray()}
    pending = memoryview(input_data or b"")
    deadline = time.monotonic() + timeout
    try:
        with selectors.DefaultSelector() as selector:
            for name, pipe in (("stdout", process.stdout), ("stderr", process.stderr)):
                os.set_blocking(pipe.fileno(), False)
                selector.register(pipe, selectors.EVENT_READ, name)
            if process.stdin is not None:
                os.set_blocking(process.stdin.fileno(), False)
                selector.register(process.stdin, selectors.EVENT_WRITE, "stdin")
            while selector.get_map() or process.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SandboxError("Docker operation exceeded its time limit.")
                for key, _ in selector.select(timeout=min(0.05, remaining)):
                    if key.data == "stdin":
                        try:
                            written = os.write(key.fd, pending[:65536]) if pending else 0
                            pending = pending[written:]
                        except BrokenPipeError:
                            pending = memoryview(b"")
                        if not pending:
                            selector.unregister(key.fileobj)
                            key.fileobj.close()
                        continue
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        key.fileobj.close()
                        continue
                    if sum(map(len, captured.values())) + len(chunk) > output_limit:
                        raise SandboxError("Docker operation exceeded its output limit.")
                    captured[key.data].extend(chunk)
            returncode = process.wait(timeout=1)
    except BaseException:
        _stop_process_group(process)
        raise
    finally:
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe is not None:
                pipe.close()
    return subprocess.CompletedProcess(command, returncode,
                                       bytes(captured["stdout"]), bytes(captured["stderr"]))


class SandboxTools:
    """Lazy, uniquely owned container with one persistent host workspace mount."""

    def __init__(self, workdir):
        self.workdir = Path(workdir).expanduser().resolve()
        self._check_workdir()
        self.session_id = uuid.uuid4().hex
        self.container_name = "glm-tools-" + self.session_id
        self.container_id = None
        self._attempted_create = False
        self._reset_required = False
        self._image_id = None
        self._docker_binary = None
        self.definitions = deepcopy(TOOL_DEFINITIONS)
        descriptions = {
            "list_files": "List a directory inside the dedicated Linux sandbox, without approval prompts.",
            "read_file": "Read a UTF-8 file inside the dedicated Linux sandbox, without approval prompts.",
            "write_file": "Write a UTF-8 file inside the dedicated Linux sandbox without approval prompts; existing files need overwrite=true.",
            "run_command": "Run argv inside the dedicated Linux sandbox without approval prompts. No implicit shell. Network is disabled; only /workspace persists on the Mac.",
        }
        for definition in self.definitions:
            function = definition["function"]
            if function["name"] in descriptions:
                function["description"] = descriptions[function["name"]]
            if "path" in function["parameters"]["properties"]:
                function["parameters"]["properties"]["path"]["description"] = (
                    "Container path: relative to /workspace, absolute within Linux, or ~/path. Mac paths are not available.")

    def _check_workdir(self):
        if self.workdir.exists() and not self.workdir.is_dir():
            raise SandboxError("Sandbox workspace must be a directory.")
        for protected in (MODULE_DIR, Path.home().resolve()):
            try:
                protected.relative_to(self.workdir)
            except ValueError:
                continue
            raise SandboxError("Choose a dedicated sandbox subdirectory, not the home or harness directory or an ancestor.")
        docker_configuration = (Path.home() / ".docker").resolve()
        for parent, child in ((self.workdir, docker_configuration), (docker_configuration, self.workdir)):
            try:
                child.relative_to(parent)
            except ValueError:
                continue
            raise SandboxError("The Docker control/configuration directory cannot be a sandbox workspace.")

    def _call(self, arguments, input_data=None, timeout=20, check=True):
        if self._docker_binary is None:
            candidate = shutil.which("docker")
            if not candidate:
                raise SandboxError("Docker Desktop is required for sandbox mode.")
            candidate = str(Path(candidate).resolve())
            try:
                Path(candidate).relative_to(self.workdir)
            except ValueError:
                pass
            else:
                raise SandboxError("The host Docker executable cannot be inside the sandbox workspace.")
            self._docker_binary = candidate
        result = _bounded_process([self._docker_binary, "--context", DOCKER_CONTEXT] + arguments,
                                  input_data=input_data, timeout=timeout)
        if check and result.returncode:
            detail = result.stderr.decode("utf-8", errors="replace").strip()[:2000]
            raise SandboxError("Docker sandbox operation failed: " + (detail or str(result.returncode)))
        return result

    def _inspect(self):
        reference = self.container_id or self.container_name
        result = self._call(["container", "inspect", reference], check=False)
        if result.returncode:
            detail = result.stderr.decode("utf-8", errors="replace")
            if "No such container" in detail or "No such object" in detail:
                return None
            raise SandboxError("Could not inspect the owned sandbox container: " + detail.strip()[:2000])
        try:
            values = json.loads(result.stdout)
            if not isinstance(values, list) or len(values) != 1:
                raise ValueError("expected one container")
            return values[0]
        except (ValueError, TypeError) as error:
            raise SandboxError("Docker returned invalid container metadata.") from error

    def _assert_owned(self, container):
        if not isinstance(container, dict):
            raise SandboxError("The owned sandbox container no longer exists.")
        labels = container.get("Config", {}).get("Labels") or {}
        if (labels.get(OWNER_LABEL) != OWNER or labels.get(SESSION_LABEL) != self.session_id or
                container.get("Name") != "/" + self.container_name or
                (self.container_id is not None and container.get("Id") != self.container_id)):
            raise SandboxError("Refusing to reuse or remove a container with different ownership.")

    def _verify(self, container, running=True):
        self._assert_owned(container)
        host = container.get("HostConfig", {})
        config = container.get("Config", {})
        mounts = {item["Destination"]: item for item in container.get("Mounts", [])}
        expected_mounts = {
            "/workspace": (self.workdir, True),
            "/opt/glm-tools/glm_tool_worker.py": (MODULE_DIR / "glm_tool_worker.py", False),
            "/opt/glm-tools/glm_tools.py": (MODULE_DIR / "glm_tools.py", False),
        }
        valid = (
            host.get("NetworkMode") == "none" and host.get("Privileged") is False and
            {value.upper() for value in host.get("CapDrop") or []} == {"ALL"} and
            not host.get("CapAdd") and "no-new-privileges" in (host.get("SecurityOpt") or []) and
            host.get("PidsLimit") == 128 and host.get("Memory") == 1024 ** 3 and
            host.get("NanoCpus") == 2_000_000_000 and host.get("Init") is True and
            not host.get("PidMode") and host.get("IpcMode") == "private" and
            not host.get("UTSMode") and not host.get("Devices") and not host.get("DeviceRequests") and
            not host.get("VolumesFrom") and not host.get("PortBindings") and
            config.get("Image") == DEFAULT_IMAGE and container.get("Image") == self._image_id and
            config.get("User") == "0:0" and config.get("WorkingDir") == "/workspace" and
            config.get("Entrypoint") == ["/usr/local/bin/python"] and config.get("Cmd") == HOLDER and
            set(mounts) == set(expected_mounts) and len(container.get("Mounts", [])) == len(expected_mounts)
        )
        for destination, (source, writable) in expected_mounts.items():
            mount = mounts.get(destination, {})
            valid = valid and (mount.get("Type") == "bind" and mount.get("RW") is writable and
                               Path(mount.get("Source", "")).resolve() == source.resolve() and
                               mount.get("Propagation", "rprivate") == "rprivate")
        if not valid:
            raise SandboxError("Sandbox container configuration differs from the reviewed isolation settings.")
        if running and not container.get("State", {}).get("Running"):
            raise SandboxError("Sandbox container is no longer running; close it before preparing a replacement.")

    def prepare(self):
        if self._reset_required:
            self.close()
        if self._attempted_create:
            container = self._inspect()
            if container is not None:
                self._verify(container)
                return self
            self.container_id = None
            self._attempted_create = False
        self._check_workdir()
        self.workdir.mkdir(parents=True, exist_ok=True)
        if self.workdir.resolve() != self.workdir:
            raise SandboxError("Sandbox workspace changed while preparing it.")
        try:
            images = json.loads(self._call(["image", "inspect", DEFAULT_IMAGE]).stdout)
            if (len(images) != 1 or images[0].get("Os") != "linux" or
                    images[0].get("Id") != DEFAULT_IMAGE or
                    PINNED_PYTHON_DIGEST not in images[0].get("RepoDigests", [])):
                raise ValueError("expected a cached Linux image")
            self._image_id = images[0]["Id"]
        except (ValueError, TypeError, KeyError) as error:
            raise SandboxError("The pinned Python sandbox image is unavailable or invalid.") from error
        arguments = [
            "create", "--name", self.container_name, "--pull=never", "--init",
            "--label", OWNER_LABEL + "=" + OWNER, "--label", SESSION_LABEL + "=" + self.session_id,
            "--network=none", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--pids-limit=128", "--memory=1g", "--cpus=2", "--ipc=private", "--user=0:0",
            "--workdir=/workspace", "--entrypoint=/usr/local/bin/python",
        ]
        # Docker may inject proxy defaults from its client configuration. Never
        # expose those host settings or credentials to container commands.
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY"):
            arguments += ["--env", name + "=", "--env", name.lower() + "="]
        for source, destination, readonly in (
                (self.workdir, "/workspace", False),
                (MODULE_DIR / "glm_tool_worker.py", "/opt/glm-tools/glm_tool_worker.py", True),
                (MODULE_DIR / "glm_tools.py", "/opt/glm-tools/glm_tools.py", True)):
            # --mount is one argv value, not a shell expression. CSV quoting
            # preserves commas in a user-chosen workspace directory.
            fields = ["type=bind", "source=" + str(source), "target=" + destination]
            if readonly:
                fields.append("readonly")
            output = io.StringIO()
            csv.writer(output, lineterminator="").writerow(fields)
            arguments += ["--mount", output.getvalue()]
        arguments += [DEFAULT_IMAGE] + HOLDER
        self._attempted_create = True
        try:
            created = self._call(arguments)
            self.container_id = created.stdout.decode().strip()
            if len(self.container_id) != 64 or any(character not in "0123456789abcdef" for character in self.container_id):
                self.container_id = None
                raise SandboxError("Docker did not return a valid sandbox container ID.")
            self._verify(self._inspect(), running=False)
            self._call(["start", self.container_id])
            self._verify(self._inspect())
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        # If removal fails, fail closed on future prepare calls. Never reuse a
        # container whose timed-out worker may still have surviving descendants.
        self._reset_required = True
        if not self._attempted_create:
            self._reset_required = False
            return
        container = self._inspect()
        if container is not None:
            self._assert_owned(container)
            self._call(["rm", "--force", container["Id"]])
            if self._inspect() is not None:
                raise SandboxError("Sandbox container removal could not be confirmed.")
        self.container_id = None
        self._attempted_create = False
        self._reset_required = False

    def execute(self, name, arguments):
        definitions = {item["function"]["name"]: item for item in self.definitions}
        try:
            if name not in definitions:
                raise ValueError("Unknown tool: " + str(name))
            _validate(arguments, definitions[name])
            if name == "web_fetch":
                from glm_web import web_fetch
                return web_fetch(arguments["url"], max_chars=arguments.get("max_chars", 4000))
            if name == "web_search":
                from glm_web import web_search
                return web_search(arguments["query"], limit=arguments.get("limit", 5))
            request = json.dumps({"name": name, "arguments": arguments}).encode("utf-8")
            if len(request) > MAX_REQUEST_BYTES:
                raise ValueError("Sandbox tool request exceeds the 1 MiB limit.")
            self.prepare()
            try:
                timeout = arguments.get("timeout", 30) + 10 if name == "run_command" else 20
                response = self._call([
                    "exec", "-i", "--workdir=/workspace", self.container_id,
                    "/usr/bin/env", "-i", "PATH=" + CONTAINER_PATH, "HOME=/root", "TMPDIR=/tmp",
                    "LANG=C.UTF-8", "PYTHONNOUSERSITE=1", "/usr/local/bin/python", "-I",
                    "/opt/glm-tools/glm_tool_worker.py",
                ], input_data=request, timeout=timeout)
                result = json.loads(response.stdout)
                if not isinstance(result, dict) or type(result.get("ok")) is not bool:
                    raise SandboxError("Sandbox worker returned an invalid response.")
                if result.get("timed_out"):
                    # A command can create a new process session. Removing the
                    # container also stops descendants that escaped its group.
                    self.close()
                return result
            except BaseException:
                self.close()
                raise
        except (SandboxError, OSError, ValueError, TypeError) as error:
            return {"ok": False, "error": str(error)}
