#!/usr/bin/env python3
"""Persistent, JSONL-only GLM chat worker for the local Router Desk server.

One process owns one chat and one sandbox. The Node server selects the verified
AWS loopback endpoint, serializes requests, and cancels by signaling this worker.
This script never starts an AWS instance or loads model weights locally.
"""

from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import stat
import sys
import tempfile
import uuid
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_glm53 import GLM53Agent
from glm_server import LlamaServerRuntime, ServerConfig


MAX_REQUEST_BYTES = 2 * 1024 * 1024
MAX_STATE_BYTES = 16 * 1024 * 1024
MAX_ATTEMPTS = 8192
WEB_TOOLS = {"web_fetch", "web_search"}
MESSAGE_ID = re.compile(r"[A-Za-z0-9_-]{1,200}\Z")


def validate_endpoint(value):
    if not isinstance(value, str) or any(ord(char) < 33 or ord(char) == 127 for char in value):
        raise ValueError("baseUrl must be a loopback HTTP URL without whitespace.")
    parsed = urlsplit(value)
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("baseUrl has an invalid port.") from error
    if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or
            parsed.username is not None or parsed.password is not None or
            parsed.query or parsed.fragment or parsed.path not in ("", "/", "/v1", "/v1/") or
            port is None or not 1024 <= port <= 65535 or
            parsed.netloc != "127.0.0.1:" + str(port)):
        raise ValueError("baseUrl must be http://127.0.0.1:<port>, with port 1024 or higher.")
    return "http://127.0.0.1:" + str(port)


def validate_request(request):
    if not isinstance(request, dict) or request.get("method") != "chat":
        raise ValueError("Expected a chat request object.")
    identifier = request.get("id")
    if not isinstance(identifier, str) or not identifier or len(identifier) > 200:
        raise ValueError("Request id must be a nonempty string of at most 200 characters.")
    params = request.get("params")
    if not isinstance(params, dict):
        raise ValueError("Chat params must be an object.")
    chat_id = params.get("chatId")
    try:
        canonical = str(uuid.UUID(chat_id)) if isinstance(chat_id, str) else None
    except ValueError:
        canonical = None
    if canonical is None or canonical != chat_id:
        raise ValueError("chatId must be a canonical lowercase UUID.")
    message_id = params.get("messageId")
    if not isinstance(message_id, str) or MESSAGE_ID.fullmatch(message_id) is None:
        raise ValueError("messageId must contain 1–200 letters, digits, underscores, or hyphens.")
    prompt = params.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 128 * 1024:
        raise ValueError("prompt must be nonempty text of at most 131072 characters.")
    mode = params.get("permissionMode", "sandbox")
    if mode not in ("sandbox", "full"):
        raise ValueError("permissionMode must be sandbox or full.")
    tools, web = params.get("tools", True), params.get("webSearch", True)
    if type(tools) is not bool or type(web) is not bool:
        raise ValueError("tools and webSearch must be booleans.")
    history = params.get("history", [])
    if not isinstance(history, list) or len(history) > 1000:
        raise ValueError("history must be a list of at most 1000 text messages.")
    for message in history:
        if (not isinstance(message, dict) or message.get("role") not in ("user", "assistant") or
                not isinstance(message.get("content"), str)):
            raise ValueError("history may contain only user and assistant text messages.")
    if sum(len(message["content"]) for message in history) > 1024 * 1024:
        raise ValueError("history exceeds the text size limit.")
    return dict(params, chatId=chat_id, messageId=message_id, prompt=prompt,
                permissionMode=mode, tools=tools, webSearch=web, history=history,
                baseUrl=validate_endpoint(params.get("baseUrl")))


def _fallback_turns(history, prompt):
    messages = list(history)
    # Some UI clients include the current final user message in their history.
    if messages and messages[-1]["role"] == "user" and messages[-1]["content"] == prompt:
        messages.pop()
    turns = []
    for message in messages:
        clean = {"role": message["role"], "content": message["content"]}
        if message["role"] == "user":
            turns.append([clean])
        elif turns:
            turns[-1].append(clean)
    return turns


def _validate_turns(turns):
    if not isinstance(turns, list):
        raise ValueError("Saved chat history has an invalid format.")
    for turn in turns:
        if not isinstance(turn, list) or not turn:
            raise ValueError("Saved chat has an invalid turn.")
        for message in turn:
            if (not isinstance(message, dict) or message.get("role") not in ("user", "assistant", "tool") or
                    not isinstance(message.get("content"), str)):
                raise ValueError("Saved chat has an invalid message.")
            if "tool_calls" in message:
                calls = message["tool_calls"]
                if not isinstance(calls, list) or message["role"] != "assistant":
                    raise ValueError("Saved chat has invalid tool calls.")
                for call in calls:
                    function = call.get("function", {}) if isinstance(call, dict) else {}
                    if (not isinstance(call, dict) or not isinstance(call.get("id"), str) or
                            not isinstance(function, dict) or not isinstance(function.get("name"), str) or
                            not isinstance(function.get("arguments"), str)):
                        raise ValueError("Saved chat has an invalid tool call.")
            if message["role"] == "tool" and not isinstance(message.get("tool_call_id"), str):
                raise ValueError("Saved chat has an invalid tool result.")


def _settle_turns(turns, journal, interrupted):
    """Insert durable results and close unfinished requests without executing them."""
    for turn in turns:
        rebuilt, pending = [], {}

        def settle():
            for identifier, call in list(pending.items()):
                entry = journal.get(identifier, {})
                if entry.get("status") == "completed":
                    result = entry["result"]
                elif not interrupted:
                    continue
                elif entry.get("status") == "started":
                    result = {"ok": False, "error": "Tool interrupted; its effects are unknown. Inspect the workspace before retrying."}
                else:
                    result = {"ok": False, "not_executed": True, "error": "Stopped before this tool was executed; it was not replayed."}
                rebuilt.append(GLM53Agent._tool_message(call, result))
                pending.pop(identifier)

        for message in turn:
            if message["role"] != "tool":
                settle()
            rebuilt.append(message)
            if message["role"] == "assistant":
                pending.update({call["id"]: call for call in message.get("tool_calls", [])})
            elif message["role"] == "tool":
                pending.pop(message["tool_call_id"], None)
        settle()
        turn[:] = rebuilt


class _ObservedTools:
    def __init__(self, worker, backend):
        self.worker, self.backend = worker, backend

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def execute(self, name, arguments):
        worker = self.worker
        call = worker._current_call(name)
        identifier = call["id"]
        worker.journal[identifier] = {"status": "started", "name": name}
        # Write before effects. Recovery treats an uncertain outcome as uncertain,
        # never as permission to replay the command.
        worker.save()
        worker.announce("tool", detail=name)
        worker.event("tool", toolCallId=identifier, name=name, arguments=arguments)
        if not worker.web_enabled and name in WEB_TOOLS:
            result = {"ok": False, "not_executed": True, "error": "Web tools are disabled for this request."}
        else:
            result = self.backend.execute(name, arguments)
        worker.journal[identifier] = {"status": "completed", "name": name, "result": result}
        worker.save()
        worker.event("tool_result", toolCallId=identifier, name=name, result=result)
        return result


class ChatWorker:
    def __init__(self, root=ROOT, emit=None, runtime_factory=LlamaServerRuntime,
                 agent_factory=GLM53Agent):
        self.root = Path(root).resolve()
        self.emit = emit or self._print_event
        self.runtime_factory, self.agent_factory = runtime_factory, agent_factory
        self.agent = None
        self.chat_id = None
        self.request_id = None
        self.message_id = None
        self.attempts = {}
        self.journal = {}
        self.web_enabled = True
        self.state_path = None
        self.lock_fd = None
        self._closed = False
        self.last_activity = None

    @staticmethod
    def _print_event(event):
        print(json.dumps(event, ensure_ascii=False, separators=(",", ":")), flush=True)

    def event(self, event, **fields):
        self.emit(dict(fields, id=self.request_id, event=event))

    def announce(self, kind, detail=None):
        current = (kind, detail)
        if self.last_activity == current:
            return
        self.last_activity = current
        text = "Using " + detail if kind == "tool" else (
            "Thinking…" if kind == "thinking" else "Generating…")
        fields = {"activity": kind, "text": text}
        if detail is not None:
            fields["detail"] = detail
        self.event("activity", **fields)

    def _bind(self, params):
        if self.chat_id is not None:
            if self.chat_id != params["chatId"]:
                raise ValueError("A worker can serve only one chat; start a separate worker.")
            return
        state_dir = self.root / ".routerdesk" / "chats"
        for directory in (state_dir.parent, state_dir):
            if directory.is_symlink():
                raise ValueError("Chat storage directory must not be a symbolic link.")
            directory.mkdir(mode=0o700, exist_ok=True)
            directory.chmod(0o700)
        lock_fd = os.open(str(state_dir / (params["chatId"] + ".lock")),
                          os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(lock_fd, 0o600)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("This chat already has an active worker. Wait for it to exit before retrying.") from error
            state_path = state_dir / (params["chatId"] + ".json")
            state = None
            try:
                descriptor = os.open(str(state_path), os.O_RDONLY | os.O_NOFOLLOW)
            except FileNotFoundError:
                descriptor = None
            if descriptor is not None:
                with os.fdopen(descriptor, "rb") as stream:
                    metadata = os.fstat(stream.fileno())
                    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > MAX_STATE_BYTES:
                        raise ValueError("Saved chat history is not a bounded regular file.")
                    os.fchmod(stream.fileno(), 0o600)
                    state = json.load(stream)
                if (not isinstance(state, dict) or state.get("version") != 1 or
                        state.get("chatId") != params["chatId"] or
                        not isinstance(state.get("attempts"), dict) or not isinstance(state.get("pending", {}), dict)):
                    raise ValueError("Saved chat state has an invalid format; start a new chat.")
                _validate_turns(state.get("turns"))
                for identifier, attempt in state["attempts"].items():
                    if (MESSAGE_ID.fullmatch(identifier) is None or not isinstance(attempt, dict) or
                            attempt.get("status") not in ("started", "completed", "error", "canceled", "interrupted")):
                        raise ValueError("Saved chat has an invalid request ledger.")
            self.root.joinpath("sandbox").mkdir(exist_ok=True)
            runtime = self.runtime_factory(ServerConfig(base_url=params["baseUrl"], n_ctx=8192,
                                                        reasoning_budget=1024, timeout=180))
            agent = self.agent_factory(runtime, workdir=self.root / "sandbox", tools=params["tools"],
                                       max_tokens=2048, permission_mode=params["permissionMode"])
            agent.turns = state["turns"] if state is not None else _fallback_turns(params["history"], params["prompt"])
            self.agent, self.chat_id, self.state_path = agent, params["chatId"], state_path
            self.attempts = state["attempts"] if state is not None else {}
            self.journal = state.get("pending", {}) if state is not None else {}
            self.lock_fd, lock_fd = lock_fd, None
            if state is not None:
                _settle_turns(self.agent.turns, self.journal, interrupted=True)
                for attempt in self.attempts.values():
                    if attempt["status"] == "started":
                        attempt["status"] = "interrupted"
                self.journal = {}
                self.save()
        finally:
            if lock_fd is not None:
                os.close(lock_fd)

    def _configure(self, params):
        agent = self.agent
        if agent.runtime.config.base_url != params["baseUrl"]:
            agent.runtime = self.runtime_factory(ServerConfig(base_url=params["baseUrl"], n_ctx=8192,
                                                              reasoning_budget=1024, timeout=180))
        agent.tools_enabled = params["tools"]
        backend = agent._backend(params["permissionMode"])
        system, definitions = agent._configuration(params["permissionMode"], backend)
        self.web_enabled = params["webSearch"]
        if not self.web_enabled:
            definitions = [definition for definition in definitions
                           if definition["function"]["name"] not in WEB_TOOLS]
            system["content"] = system["content"].split("\nAvailable tools in this session:")[0]
            if agent.tools_enabled:
                system["content"] += "\nAvailable tools in this session: " + ", ".join(
                    definition["function"]["name"] for definition in definitions) + "."
            system["content"] += "\nWeb tools are disabled for this request. Do not call web_fetch or web_search."
        system["content"] = system["content"].replace("with the CLI", "with the Router Desk permission control")
        agent.system, agent._definitions = system, definitions
        agent.permission_mode = params["permissionMode"]
        agent.tools = _ObservedTools(self, backend)

    def _current_call(self, name):
        if not self.agent.turns:
            raise RuntimeError("Tool execution has no active conversation turn.")
        turn = self.agent.turns[-1]
        recorded = {message["tool_call_id"] for message in turn if message.get("role") == "tool"}
        for message in reversed(turn):
            if message.get("role") == "assistant" and message.get("tool_calls"):
                for call in message["tool_calls"]:
                    if call["id"] not in recorded and call["id"] not in self.journal:
                        if call["function"]["name"] != name:
                            raise RuntimeError("Tool execution does not match the pending model call.")
                        return call
        raise RuntimeError("Tool execution has no new correlated model call.")

    def save(self):
        if self.agent is None or self.state_path is None:
            return
        turns = deepcopy(self.agent.turns)
        _settle_turns(turns, self.journal, interrupted=False)
        state = {"version": 1, "chatId": self.chat_id, "turns": turns,
                 "attempts": self.attempts, "pending": self.journal}
        data = json.dumps(state, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(data) > MAX_STATE_BYTES:
            raise ValueError("Saved chat reached its storage limit; start a new chat.")
        descriptor, temporary = tempfile.mkstemp(prefix=".chat-", suffix=".tmp", dir=str(self.state_path.parent))
        try:
            with os.fdopen(descriptor, "wb") as stream:
                os.fchmod(stream.fileno(), 0o600)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.state_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _finish_attempt(self, status):
        if self.message_id is not None:
            self.attempts[self.message_id]["status"] = status
            _settle_turns(self.agent.turns, self.journal, interrupted=status != "completed")
            self.journal = {}
            self.save()

    def handle(self, request):
        self.request_id = request.get("id") if isinstance(request, dict) else None
        self.message_id = None
        self.last_activity = None
        try:
            params = validate_request(request)
            self._bind(params)
            if params["messageId"] in self.attempts:
                raise ValueError("This message was already attempted. Send a new message to continue; its tools will not be replayed.")
            if len(self.attempts) >= MAX_ATTEMPTS:
                raise ValueError("This chat reached its request limit; start a new chat.")
            self._configure(params)
            self.message_id = params["messageId"]
            self.attempts[self.message_id] = {"status": "started"}
            self.journal = {}
            self.save()
            self.event("activity", activity="thinking", text="Preparing local tools…")
            self.agent.prepare()

            def on_text(text):
                self.announce("generating")
                self.event("text", text=text)

            self.announce("thinking")
            self.agent.process(params["prompt"], on_text=on_text,
                               on_reasoning=lambda _text: self.announce("thinking"))
            self._finish_attempt("completed")
            self.event("done", data={"chatId": self.chat_id, "messageId": self.message_id,
                                     "permissions": self.agent.permission_status()})
        except KeyboardInterrupt:
            self._finish_attempt("canceled")
            self.event("error", error="Canceled. Completed tool actions were retained and will not be replayed.")
            raise
        except Exception as error:
            try:
                self._finish_attempt("error")
            except Exception as save_error:
                self.event("error", error="{}; chat persistence also failed: {}".format(error, save_error)[:2000])
            else:
                self.event("error", error=str(error)[:2000])
        finally:
            self.request_id = None
            self.message_id = None

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.save()
        finally:
            try:
                if self.agent is not None:
                    self.agent.close()
            finally:
                if self.lock_fd is not None:
                    os.close(self.lock_fd)
                    self.lock_fd = None


@contextmanager
def termination_handlers():
    previous = {}

    def terminate(_signum, _frame):
        raise KeyboardInterrupt()

    try:
        for signum in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
            previous[signum] = signal.signal(signum, terminate)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def main():
    output = sys.stdout

    def emit(event):
        output.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
        output.flush()

    worker = ChatWorker(emit=emit)
    try:
        with termination_handlers(), redirect_stdout(sys.stderr):
            while True:
                line = sys.stdin.buffer.readline(MAX_REQUEST_BYTES + 1)
                if not line:
                    break
                if len(line) > MAX_REQUEST_BYTES:
                    emit({"id": None, "event": "error", "error": "Request exceeds the JSONL size limit."})
                    return 1
                try:
                    request = json.loads(line)
                except (ValueError, UnicodeError):
                    emit({"id": None, "event": "error", "error": "Request is not valid JSON."})
                    continue
                worker.handle(request)
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        return 1
    finally:
        # A second signal must not cut short container cleanup or the last save.
        with termination_handlers(), redirect_stdout(sys.stderr):
            for signum in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
                signal.signal(signum, signal.SIG_IGN)
            try:
                worker.close()
            except Exception as error:
                print("Chat worker cleanup failed: " + str(error), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
