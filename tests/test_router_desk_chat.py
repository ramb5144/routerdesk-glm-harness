import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from glm_tools import TOOL_DEFINITIONS
SPEC = importlib.util.spec_from_file_location(
    "router_desk_chat", Path(__file__).resolve().parents[1] / "scripts" / "router_desk_chat.py")
bridge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bridge)


CHAT_ID = "4b0da981-afb5-485b-8c09-ae6e424deec1"


def response(deltas, finish="stop", error=None):
    return {"deltas": deltas, "finish": finish, "error": error}


def tool_call(identifier, name, arguments):
    return {"tool_calls": [{"index": 0, "id": identifier, "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)}}]}


class FakeRuntime:
    def __init__(self, config, responses):
        self.config = config
        self.n_ctx = config.n_ctx
        self.responses = responses
        self.last_stats = {}
        self.last_finish_reason = None
        self.calls = []

    def count_tokens(self, messages, tools=None):
        return 100

    def stream(self, messages, **kwargs):
        self.calls.append({"messages": copy.deepcopy(messages), "kwargs": copy.deepcopy(kwargs)})
        self.last_stats = {"stream_complete": False}
        self.last_finish_reason = None
        result = self.responses.pop(0)
        for delta in result["deltas"]:
            if callable(delta):
                delta()
            else:
                yield delta
        if result["error"] is not None:
            raise result["error"]
        self.last_finish_reason = result["finish"]
        self.last_stats = {"stream_complete": True}


class FakeTools:
    instances = []
    execute_hook = None

    def __init__(self, workdir, approve=None, full_access=False):
        self.workdir = Path(workdir).resolve()
        self.definitions = copy.deepcopy(TOOL_DEFINITIONS)
        self.full_access = full_access
        self.approve = approve
        self.prepared = 0
        self.closed = 0
        self.executed = []
        self.instances.append(self)

    def prepare(self):
        self.prepared += 1

    def close(self):
        self.closed += 1

    def execute(self, name, arguments):
        self.executed.append((name, arguments))
        if type(self).execute_hook is not None:
            return type(self).execute_hook(self, name, arguments)
        return {"ok": True, "content": "fixture"}


class ChatBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.events = []
        self.responses = []
        self.runtimes = []
        self.workers = []
        FakeTools.instances = []
        FakeTools.execute_hook = None
        self.patches = [patch("agent_glm53.SandboxTools", FakeTools), patch("agent_glm53.LocalTools", FakeTools)]
        for context in self.patches:
            context.start()
            self.addCleanup(context.stop)
        self.addCleanup(self.close_workers)

    def close_workers(self):
        for worker in self.workers:
            worker.close()

    def runtime(self, config):
        runtime = FakeRuntime(config, self.responses)
        self.runtimes.append(runtime)
        return runtime

    def worker(self, emit=None):
        worker = bridge.ChatWorker(root=self.root, emit=emit or self.events.append,
                                   runtime_factory=self.runtime)
        self.workers.append(worker)
        return worker

    def request(self, message_id="message_1", **params):
        return {"id": "request-" + message_id, "method": "chat", "params": {
            "chatId": CHAT_ID, "messageId": message_id, "prompt": "hello",
            "baseUrl": "http://127.0.0.1:18080", **params,
        }}

    def saved(self):
        return json.loads((self.root / ".routerdesk" / "chats" / (CHAT_ID + ".json")).read_text())

    def test_streams_content_without_revealing_reasoning(self):
        self.responses.append(response([
            {"reasoning_content": "secret reasoning fragment"},
            {"reasoning_content": "more private reasoning"},
            {"content": "Hel"},
            lambda: self.assertEqual([event["text"] for event in self.events if event["event"] == "text"], ["Hel"]),
            {"content": "lo"},
        ]))
        worker = self.worker()
        worker.handle(self.request())
        self.assertEqual([event["text"] for event in self.events if event["event"] == "text"], ["Hel", "lo"])
        self.assertNotIn("secret reasoning", json.dumps(self.events))
        self.assertEqual(self.events[-1]["event"], "done")
        self.assertEqual(worker.agent.permission_mode, "sandbox")
        self.assertEqual(worker.agent.max_tokens, 2048)
        self.assertEqual(worker.agent.runtime.n_ctx, 8192)
        self.assertEqual(worker.agent.runtime.config.reasoning_budget, 1024)
        self.assertEqual(self.saved()["attempts"]["message_1"]["status"], "completed")
        thinking = [event for event in self.events if event.get("text") == "Thinking…"]
        self.assertEqual(len(thinking), 1)

    def test_tool_events_and_durable_results_are_correlated_without_reexecution(self):
        self.responses.extend([
            response([tool_call("call-1", "write_file", {"path": "hello.txt", "content": "hello"})], "tool_calls"),
            response([{"content": "Created it."}]),
        ])

        def execute(_backend, _name, _arguments):
            state = self.saved()
            self.assertEqual(state["pending"]["call-1"]["status"], "started")
            self.assertEqual(state["attempts"]["message_1"]["status"], "started")
            return {"ok": True, "path": "hello.txt"}

        FakeTools.execute_hook = execute

        def emit(event):
            self.events.append(event)
            if event["event"] == "tool_result":
                results = [message for message in self.saved()["turns"][-1] if message["role"] == "tool"]
                self.assertEqual(results[-1]["tool_call_id"], "call-1")

        worker = self.worker(emit=emit)
        worker.handle(self.request())
        tools = [event for event in self.events if event["event"] in ("tool", "tool_result")]
        self.assertEqual([event["event"] for event in tools], ["tool", "tool_result"])
        self.assertTrue(all(event["toolCallId"] == "call-1" for event in tools))
        self.assertEqual(len(FakeTools.instances[0].executed), 1)
        self.assertEqual(self.saved()["turns"], worker.agent.turns)

    def test_same_worker_preserves_agent_sandbox_and_full_tool_history(self):
        self.responses.extend([
            response([tool_call("read-1", "read_file", {"path": "hello.txt"})], "tool_calls"),
            response([{"content": "fixture"}]), response([{"content": "Remembered."}]),
        ])
        worker = self.worker()
        worker.handle(self.request())
        agent, backend = worker.agent, worker.agent._sandbox_tools
        worker.handle(self.request("message_2", prompt="What did it contain?", history=[]))
        self.assertIs(worker.agent, agent)
        self.assertIs(worker.agent._sandbox_tools, backend)
        self.assertTrue(any(message.get("tool_call_id") == "read-1"
                            for message in self.runtimes[0].calls[-1]["messages"]))
        self.assertEqual(len(worker.agent.turns), 2)

    def test_restart_recovers_tool_history_and_rejects_duplicate_message_id(self):
        self.responses.extend([
            response([tool_call("read-1", "read_file", {"path": "hello.txt"})], "tool_calls"),
            response([{"content": "fixture"}]), response([{"content": "Remembered."}]),
        ])
        old = self.worker()
        old.handle(self.request())
        old.close()
        new = self.worker()
        new.handle(self.request(prompt="Run the same action again"))
        self.assertEqual(self.events[-1]["event"], "error")
        self.assertIn("already attempted", self.events[-1]["error"])
        self.assertEqual(len(self.responses), 1)
        new.handle(self.request("message_2", prompt="What was the result?", history=[]))
        self.assertTrue(any(message.get("tool_call_id") == "read-1"
                            for message in self.runtimes[-1].calls[-1]["messages"]))

    def test_web_disabled_filters_schema_and_execution_but_keeps_file_tools(self):
        self.responses.extend([
            response([tool_call("web-1", "web_fetch", {"url": "https://example.com"})], "tool_calls"),
            response([tool_call("read-1", "read_file", {"path": "hello.txt"})], "tool_calls"),
            response([{"content": "Done"}]),
        ])
        worker = self.worker()
        worker.handle(self.request(webSearch=False))
        names = {definition["function"]["name"] for definition in self.runtimes[0].calls[0]["kwargs"]["tools"]}
        self.assertEqual(names, {"list_files", "read_file", "write_file", "run_command"})
        self.assertEqual(FakeTools.instances[0].executed, [("read_file", {"path": "hello.txt"})])
        web = next(event for event in self.events if event["event"] == "tool_result" and event["name"] == "web_fetch")
        self.assertTrue(web["result"]["not_executed"])

    def test_disabled_tools_never_prepare_or_execute(self):
        self.responses.append(response([tool_call("call-1", "write_file", {"path": "no.txt", "content": "no"})], "tool_calls"))
        worker = self.worker()
        worker.handle(self.request(tools=False))
        self.assertEqual(FakeTools.instances[0].prepared, 0)
        self.assertEqual(FakeTools.instances[0].executed, [])
        self.assertEqual(self.runtimes[0].calls[0]["kwargs"]["tools"], [])
        self.assertEqual(self.events[-1]["data"]["permissions"]["mode"], "disabled")

    def test_permission_changes_are_applied_at_request_boundary(self):
        self.responses.extend([response([{"content": "One"}]), response([{"content": "Two"}]),
                               response([{"content": "Three"}])])
        worker = self.worker()
        worker.handle(self.request())
        sandbox = worker.agent._sandbox_tools
        worker.handle(self.request("message_2", permissionMode="full"))
        self.assertTrue(worker.agent.tools.backend.full_access)
        self.assertIsNone(worker.agent.tools.backend.approve)
        self.assertTrue(self.events[-1]["data"]["permissions"]["full_mac_access"])
        worker.handle(self.request("message_3", permissionMode="sandbox"))
        self.assertIs(worker.agent.tools.backend, sandbox)
        self.assertEqual(sandbox.closed, 0)

    def test_text_history_used_only_on_first_load_and_current_prompt_not_duplicated(self):
        self.responses.extend([response([{"content": "One"}]), response([{"content": "Two"}])])
        worker = self.worker()
        worker.handle(self.request(history=[{"role": "user", "content": "earlier"},
                                           {"role": "assistant", "content": "answer"},
                                           {"role": "user", "content": "hello"}]))
        self.assertEqual([message["content"] for message in self.runtimes[0].calls[0]["messages"]
                          if message["role"] == "user"], ["earlier", "hello"])
        worker.handle(self.request("message_2", history=[{"role": "user", "content": "ignore-me"}]))
        self.assertNotIn("ignore-me", json.dumps(worker.agent.turns))

    def test_signal_during_tool_retains_uncertain_result_and_prevents_replay(self):
        self.responses.append(response([tool_call("call-1", "run_command", {"argv": ["printf", "hello"]})], "tool_calls"))

        def interrupt(*_args):
            raise KeyboardInterrupt()

        FakeTools.execute_hook = interrupt
        worker = self.worker()
        with self.assertRaises(KeyboardInterrupt):
            worker.handle(self.request())
        state = self.saved()
        self.assertEqual(state["attempts"]["message_1"]["status"], "canceled")
        result = next(message for message in state["turns"][-1] if message["role"] == "tool")
        self.assertIn("effects are unknown", json.loads(result["content"])["error"])
        worker.close()
        self.assertEqual(FakeTools.instances[0].closed, 1)
        new = self.worker()
        new.handle(self.request())
        self.assertIn("already attempted", self.events[-1]["error"])

    def test_crash_recovery_closes_pending_calls_without_replay(self):
        self.responses.append(response([{"content": "Initial"}]))
        worker = self.worker()
        worker.handle(self.request())
        worker.close()
        state = self.saved()
        state["turns"].append([
            {"role": "user", "content": "unfinished"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "uncertain", "type": "function", "function": {"name": "run_command", "arguments": "{}"}},
                {"id": "pending", "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
            ]},
        ])
        state["attempts"]["crashed"] = {"status": "started"}
        state["pending"] = {"uncertain": {"status": "started", "name": "run_command"}}
        worker.state_path.write_text(json.dumps(state))
        new = self.worker()
        new.handle(self.request("crashed"))
        recovered = self.saved()
        self.assertEqual(recovered["attempts"]["crashed"]["status"], "interrupted")
        results = {message["tool_call_id"]: json.loads(message["content"])
                   for message in recovered["turns"][-1] if message["role"] == "tool"}
        self.assertIn("effects are unknown", results["uncertain"]["error"])
        self.assertTrue(results["pending"]["not_executed"])
        self.assertFalse(FakeTools.instances[-1].executed)

    def test_generation_failure_is_persisted_and_duplicate_cannot_retry(self):
        self.responses.append(response([{"content": "partial"}], error=OSError("connection lost")))
        worker = self.worker()
        worker.handle(self.request())
        self.assertEqual(self.events[-1]["event"], "error")
        self.assertEqual(self.saved()["attempts"]["message_1"]["status"], "error")
        worker.handle(self.request())
        self.assertIn("already attempted", self.events[-1]["error"])

    def test_only_one_process_may_own_chat_and_worker_rejects_other_chat(self):
        self.responses.append(response([{"content": "One"}]))
        first = self.worker()
        first.handle(self.request())
        second = self.worker()
        second.handle(self.request("message_2"))
        self.assertIn("active worker", self.events[-1]["error"])
        first.handle(self.request("message_3", chatId="5b0da981-afb5-485b-8c09-ae6e424deec1"))
        self.assertIn("only one chat", self.events[-1]["error"])

    def test_state_permissions_are_private_and_close_is_idempotent(self):
        self.responses.append(response([{"content": "One"}]))
        worker = self.worker()
        worker.handle(self.request())
        self.assertEqual(stat.S_IMODE(worker.state_path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(worker.state_path.parent.stat().st_mode), 0o700)
        worker.close()
        worker.close()
        self.assertEqual(FakeTools.instances[0].closed, 1)

    def test_corrupt_history_fails_closed_without_model_request(self):
        directory = self.root / ".routerdesk" / "chats"
        directory.mkdir(parents=True)
        (directory / (CHAT_ID + ".json")).write_text("not json")
        self.worker().handle(self.request())
        self.assertEqual(self.events[-1]["event"], "error")
        self.assertFalse(self.runtimes)

    def test_strict_validation_rejects_paths_bad_modes_and_nonboolean_settings(self):
        for params in ({"chatId": "../bad"}, {"chatId": CHAT_ID.upper()}, {"messageId": "../bad"},
                       {"permissionMode": "auto"}, {"tools": "false"}, {"webSearch": 1},
                       {"history": [{"role": "system", "content": "bad"}]}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                bridge.validate_request(self.request(**params))

    def test_endpoint_validation_allows_only_canonical_loopback_ports(self):
        self.assertEqual(bridge.validate_endpoint("http://127.0.0.1:18080/v1/"), "http://127.0.0.1:18080")
        for url in ("http://localhost:18080", "http://169.254.169.254:18080", "http://127.0.0.1:80",
                    "https://127.0.0.1:18080", "http://127.0.0.1:18080/other", "http://user@127.0.0.1:18080",
                    "http://127.0.0.1:18080?x=y", "http://127.0.0.1:18080#x", "http://127.0.0.1:018080",
                    "http://127.0.0.1:18080\n", "http://[::1]:18080"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                bridge.validate_endpoint(url)

    def test_signal_handlers_interrupt_then_restore(self):
        original = signal.getsignal(signal.SIGTERM)
        with bridge.termination_handlers():
            with self.assertRaises(KeyboardInterrupt):
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        self.assertEqual(signal.getsignal(signal.SIGTERM), original)

    def test_jsonl_eof_closes_worker_and_stdout_contains_only_json(self):
        output = io.StringIO()
        fake_worker = SimpleNamespace(handle=lambda _request: print("internal diagnostic"), close=lambda: None)
        stdin = SimpleNamespace(buffer=io.BytesIO(b'{"id":"one","method":"chat"}\n'))
        with patch.object(bridge, "ChatWorker", return_value=fake_worker), patch("sys.stdin", stdin), \
                patch("sys.stdout", output), patch("sys.stderr", io.StringIO()):
            self.assertEqual(bridge.main(), 0)
        self.assertEqual(output.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
