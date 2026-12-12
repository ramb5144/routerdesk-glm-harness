"""Validated local tools, with scoped defaults and an explicit full-access mode."""

from copy import deepcopy
import os
from pathlib import Path
import selectors
import signal
import subprocess
import stat
import tempfile
import time


def _function(name, description, properties, required=()):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(required), "additionalProperties": False},
    }}


TOOL_DEFINITIONS = [
    _function("list_files", "List one directory inside the working directory.", {
        "path": {"type": "string", "description": "Relative directory; defaults to ."},
        "limit": {"type": "integer", "minimum": 1, "maximum": 200},
    }),
    _function("read_file", "Read a UTF-8 text file inside the working directory.", {
        "path": {"type": "string"},
        "max_chars": {"type": "integer", "minimum": 1, "maximum": 16000},
    }, ("path",)),
    _function("write_file", "Write a UTF-8 file after user approval; existing files need overwrite=true.", {
        "path": {"type": "string"}, "content": {"type": "string"},
        "overwrite": {"type": "boolean"},
    }, ("path", "content")),
    _function("run_command", "Run argv in the working directory after user approval. No implicit shell; not sandboxed.", {
        "argv": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 128},
        "timeout": {"type": "number", "exclusiveMinimum": 0, "maximum": 120},
    }, ("argv",)),
    _function("web_fetch", "Fetch and read a public HTTP(S) webpage or text URL. Returns title, source URL, text and links; no JavaScript.", {
        "url": {"type": "string", "minLength": 1, "maxLength": 4096},
        "max_chars": {"type": "integer", "minimum": 1, "maximum": 12000},
    }, ("url",)),
    _function("web_search", "Search the public web for current information. Returns source titles, URLs and snippets; open useful results with web_fetch.", {
        "query": {"type": "string", "minLength": 1, "maxLength": 500},
        "limit": {"type": "integer", "minimum": 1, "maximum": 5},
    }, ("query",)),
]


def _validate(arguments, definition):
    if not isinstance(arguments, dict):
        raise ValueError("Arguments must be a JSON object.")
    schema = definition["function"]["parameters"]
    unknown = set(arguments) - set(schema["properties"])
    missing = set(schema["required"]) - set(arguments)
    if unknown:
        raise ValueError("Unknown arguments: " + ", ".join(sorted(unknown)))
    if missing:
        raise ValueError("Missing arguments: " + ", ".join(sorted(missing)))
    for key, value in arguments.items():
        prop = schema["properties"][key]
        kind = prop["type"]
        valid = {"string": isinstance(value, str), "boolean": isinstance(value, bool),
                 "integer": type(value) is int, "number": type(value) in (int, float),
                 "array": isinstance(value, list)}[kind]
        if not valid:
            raise ValueError("{} must have type {}.".format(key, kind))
        if kind in {"integer", "number"}:
            if "minimum" in prop and value < prop["minimum"]:
                raise ValueError(key + " is too small.")
            if "exclusiveMinimum" in prop and not value > prop["exclusiveMinimum"]:
                raise ValueError(key + " must be positive.")
            if "maximum" in prop and not value <= prop["maximum"]:
                raise ValueError(key + " is too large.")
        if kind == "array":
            if not prop["minItems"] <= len(value) <= prop["maxItems"]:
                raise ValueError(key + " has an invalid number of items.")
            if any(not isinstance(item, str) or "\0" in item for item in value):
                raise ValueError(key + " must contain strings without NUL characters.")
            if not value[0]:
                raise ValueError("The executable cannot be empty.")
        if kind == "string" and key == "path" and (not value or "\0" in value):
            raise ValueError("path must be nonempty and contain no NUL characters.")
        if kind == "string":
            if "minLength" in prop and len(value) < prop["minLength"]:
                raise ValueError(key + " is too short.")
            if "maxLength" in prop and len(value) > prop["maxLength"]:
                raise ValueError(key + " is too long.")


def _stop_process_group(process):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        if sig == signal.SIGTERM:
            try:
                process.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                pass
    process.wait(timeout=1)


def _run_argv(argv, cwd, timeout, output_limit=16000):
    """Drain both pipes while retaining bounded output; kill descendants on timeout."""
    process = subprocess.Popen(argv, cwd=str(cwd), shell=False, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               start_new_session=True)
    captured = {"stdout": bytearray(), "stderr": bytearray()}
    truncated = {"stdout": False, "stderr": False}
    timed_out = False
    deadline = time.monotonic() + timeout
    try:
        with selectors.DefaultSelector() as selector:
            for name, pipe in (("stdout", process.stdout), ("stderr", process.stderr)):
                os.set_blocking(pipe.fileno(), False)
                selector.register(pipe, selectors.EVENT_READ, name)
            while selector.get_map() or process.poll() is None:
                if not timed_out and time.monotonic() >= deadline:
                    timed_out = True
                    _stop_process_group(process)
                    # Give closed pipes one bounded drain after process-group cleanup.
                    deadline = time.monotonic() + 0.25
                for key, _ in selector.select(timeout=max(0, min(0.05, deadline - time.monotonic()))):
                    chunk = os.read(key.fileobj.fileno(), 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        key.fileobj.close()
                        continue
                    name = key.data
                    remaining = output_limit - len(captured[name])
                    captured[name].extend(chunk[:remaining])
                    truncated[name] |= len(chunk) > remaining
                if timed_out and (not selector.get_map() or time.monotonic() >= deadline):
                    break
            returncode = process.wait(timeout=1)
    except BaseException:
        _stop_process_group(process)
        raise
    finally:
        process.stdout.close()
        process.stderr.close()
    return {"ok": returncode == 0 and not timed_out, "returncode": returncode,
            "timed_out": timed_out,
            "stdout": captured["stdout"].decode("utf-8", errors="replace"),
            "stderr": captured["stderr"].decode("utf-8", errors="replace"),
            "stdout_truncated": truncated["stdout"], "stderr_truncated": truncated["stderr"]}


def _write_atomic(path, encoded, overwrite):
    """Prepare the complete file before publishing it; retain existing permissions."""
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            if mode is not None:
                os.fchmod(handle.fileno(), mode)
        if overwrite:
            os.replace(temporary, path)
        else:
            # Hard-link publication fails atomically if the destination already exists.
            os.link(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


class LocalTools:
    definitions = TOOL_DEFINITIONS

    def __init__(self, workdir, approve=None, full_access=False):
        self.workdir = Path(workdir).expanduser().resolve(strict=True)
        if not self.workdir.is_dir():
            raise ValueError("Working directory must be a directory.")
        if type(full_access) is not bool:
            raise ValueError("full_access must be a boolean.")
        self.full_access = full_access
        self.approve = approve or (lambda _name, _arguments: False)
        self.definitions = deepcopy(TOOL_DEFINITIONS)
        if full_access:
            descriptions = {
                "list_files": "List a directory accessible to this process; operating system permissions apply.",
                "read_file": "Read a UTF-8 text file accessible to this process; operating system permissions apply.",
                "write_file": "Write a UTF-8 file without approval prompts; existing files need overwrite=true. Operating system permissions apply.",
                "run_command": "Run argv in the working directory without approval prompts. No implicit shell; not sandboxed. Operating system permissions apply.",
            }
            for definition in self.definitions:
                function = definition["function"]
                if function["name"] in descriptions:
                    function["description"] = descriptions[function["name"]]
                if "path" in function["parameters"]["properties"]:
                    function["parameters"]["properties"]["path"]["description"] = (
                        "Absolute path, ~/path, or a path relative to the working directory.")

    def _path(self, value):
        if self.full_access:
            value = Path(value).expanduser()
        path = (self.workdir / value).resolve()
        if not self.full_access:
            try:
                path.relative_to(self.workdir)
            except ValueError:
                raise ValueError("File paths must stay inside the working directory.")
        return path

    def _display_path(self, path):
        try:
            return str(path.relative_to(self.workdir))
        except ValueError:
            return str(path)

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
            if name == "list_files":
                path = self._path(arguments.get("path", "."))
                entries = sorted(path.iterdir(), key=lambda item: item.name)
                limit = arguments.get("limit", 100)
                return {"ok": True, "path": self._display_path(path),
                        "entries": [{"name": item.name,
                                     "type": "symlink" if item.is_symlink() else "directory" if item.is_dir() else "file"}
                                    for item in entries[:limit]], "truncated": len(entries) > limit}
            if name == "read_file":
                path = self._path(arguments["path"])
                if not path.is_file():
                    raise ValueError("read_file requires an existing regular file.")
                limit = arguments.get("max_chars", 6000)
                with path.open("r", encoding="utf-8", errors="replace") as handle:
                    content = handle.read(limit + 1)
                return {"ok": True, "path": self._display_path(path),
                        "content": content[:limit], "truncated": len(content) > limit}
            if name == "write_file":
                path = self._path(arguments["path"])
                overwrite = arguments.get("overwrite", False)
                if path.exists() and not path.is_file():
                    raise ValueError("write_file requires a regular file path.")
                if path.exists() and not overwrite:
                    raise ValueError("File exists; set overwrite=true to replace it.")
                encoded = arguments["content"].encode("utf-8")
                if not self.full_access and not self.approve(name, arguments):
                    return {"ok": False, "denied": True, "error": "User declined this write."}
                path = self._path(arguments["path"])
                if path.exists() and not path.is_file():
                    raise ValueError("write_file requires a regular file path.")
                path.parent.mkdir(parents=True, exist_ok=True)
                _write_atomic(path, encoded, overwrite)
                return {"ok": True, "path": self._display_path(path),
                        "characters_written": len(arguments["content"])}
            if not self.full_access and not self.approve(name, arguments):
                return {"ok": False, "denied": True, "error": "User declined this command."}
            return _run_argv(arguments["argv"], self.workdir, arguments.get("timeout", 30))
        except (OSError, ValueError, TypeError) as error:
            return {"ok": False, "error": str(error)}
