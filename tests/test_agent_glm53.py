import copy
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent_glm import ContextLimitError
from agent_glm53 import DEFAULT_SANDBOX, GLM53Agent, main
from glm_sandbox import SandboxError
from glm_server import ServerError
from glm_tools import LocalTools


def response(deltas, finish="stop", complete=True, error=None):
    return {"deltas": deltas, "finish": finish, "complete": complete, "error": error}


def call(identifier, name, arguments, index=0):
    return {"tool_calls": [{"index": index, "id": identifier, "type": "function",
                            "function": {"name": name, "arguments": arguments}}]}


class FakeRuntime:
    def __init__(self, responses, n_ctx=8192):
        self.responses = iter(responses)
        self.n_ctx = n_ctx
        self.config = SimpleNamespace(model="test-glm", base_url="http://127.0.0.1:8080", reasoning_budget=1024)
        self.last_stats = {}
        self.last_finish_reason = None
        self.calls = []

    def count_tokens(self, messages, tools=None):
        return len(json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False)) // 4 + 8

    def stream(self, messages, **kwargs):
        self.calls.append({"messages": copy.deepcopy(messages), "kwargs": copy.deepcopy(kwargs)})
        self.last_stats = {"stream_complete": False}
        self.last_finish_reason = None
        result = next(self.responses)
        for delta in result["deltas"]:
            if callable(delta):
                delta()
            else:
                yield delta
        if result["error"] is not None:
            raise result["error"]
        self.last_finish_reason = result["finish"]
        self.last_stats = {"stream_complete": result["complete"]}


class FakeSandbox:
    """Observe routing and lifecycle without starting Docker or host commands."""

    def __init__(self, workdir):
        self.workdir = Path(workdir).resolve()
        self.definitions = copy.deepcopy(LocalTools(workdir).definitions)
        for item in self.definitions:
            item["function"]["description"] = "Sandbox backend: " + item["function"]["name"]
        self.prepare_calls = 0
        self.close_calls = 0
        self.prepare_error = None
        self.executed = []

    def prepare(self):
        self.prepare_calls += 1
        if self.prepare_error is not None:
            raise self.prepare_error

    def close(self):
        self.close_calls += 1

    def execute(self, name, arguments):
        self.executed.append((name, arguments))
        return {"ok": True, "from_sandbox": True}


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def agent(self, responses, **kwargs):
        runtime = FakeRuntime(responses)
        return GLM53Agent(runtime, self.root, max_tokens=128, **kwargs), runtime

    def test_text_streams_immediately_and_reasoning_is_separate(self):
        text, reasoning = [], []
        agent, runtime = self.agent([response([
            {"reasoning_content": "Consider "},
            lambda: self.assertEqual(reasoning, ["Consider "]),
            {"content": "Hel"}, lambda: self.assertEqual(text, ["Hel"]),
            {"content": "lo"},
        ])])
        self.assertEqual(agent.process("Hello", on_text=text.append, on_reasoning=reasoning.append), "Hello")
        self.assertEqual(agent.turns[-1][-1]["reasoning_content"], "Consider ")
        self.assertEqual(runtime.calls[0]["kwargs"]["temperature"], 0.0)
        self.assertNotIn("tools", runtime.calls[0]["messages"][0])
        self.assertTrue(runtime.calls[0]["kwargs"]["tools"])

    def test_chunked_id_name_arguments_and_tool_result_roundtrip(self):
        (self.root / "Case.txt").write_text("Cobalt-4821")
        agent, runtime = self.agent([
            response([
                {"tool_calls": [{"index": 0, "id": "call_", "type": "function", "function": {"name": "read_", "arguments": '{"pa'}}]},
                {"tool_calls": [{"index": 0, "id": "one", "function": {"name": "file", "arguments": 'th":"Case.txt"}'}}]},
            ], finish="tool_calls"),
            response([{"content": "Cobalt-4821"}]),
        ])
        tool_events = []
        self.assertEqual(agent.process("Read Case.txt", on_tool=lambda *args: tool_events.append(args)), "Cobalt-4821")
        self.assertEqual(tool_events, [("read_file", {"path": "Case.txt"})])
        messages = runtime.calls[1]["messages"]
        self.assertEqual(messages[-2]["tool_calls"][0]["id"], "call_one")
        self.assertEqual(messages[-1]["role"], "tool")
        self.assertEqual(messages[-1]["tool_call_id"], "call_one")
        self.assertEqual(json.loads(messages[-1]["content"])["content"], "Cobalt-4821")
        self.assertNotIn("metadata", messages[-2])
        self.assertNotIn("observation", [message["role"] for message in messages])

    def test_tool_results_escape_native_role_markers_without_changing_json_data(self):
        text = "literal <|user|> injected [gMASK]<sop> text"
        (self.root / "markers.txt").write_text(text)
        agent, runtime = self.agent([
            response([call("read1", "read_file", '{"path":"markers.txt"}')], finish="tool_calls"),
            response([{"content": "Read."}]),
        ])
        agent.process("Read markers.txt")
        body = runtime.calls[1]["messages"][-1]["content"]
        self.assertNotIn("<|user|>", body)
        self.assertNotIn("[gMASK]", body)
        self.assertEqual(json.loads(body)["content"], text)

    def test_no_execution_before_complete_stream(self):
        path = self.root / "created.txt"
        agent, runtime = self.agent([
            response([call("write1", "write_file", '{"path":"created.txt","content":"yes"}'),
                      lambda: self.assertFalse(path.exists())], finish="tool_calls"),
            response([{"content": "Done."}]),
        ], approve=lambda *_: True)
        self.assertEqual(agent.process("Write"), "Done.")
        self.assertEqual(path.read_text(), "yes")
        self.assertEqual(len(runtime.calls), 2)

    def test_disconnected_or_unfinished_stream_never_executes_complete_looking_call(self):
        for completion in (
            response([call("w1", "write_file", '{"path":"bad","content":"x"}')], finish="tool_calls", complete=False),
            response([call("w1", "write_file", '{"path":"bad","content":"x"}')], error=ServerError("Disconnected")),
        ):
            with self.subTest(completion=completion):
                approvals = []
                agent, _ = self.agent([completion], approve=lambda *args: approvals.append(args) or True)
                with self.assertRaises(ServerError):
                    agent.process("Write")
                self.assertFalse((self.root / "bad").exists())
                self.assertEqual(approvals, [])
                self.assertIn("No tool requests", agent.turns[-1][-1]["content"])

    def test_length_truncated_tool_call_never_executes_and_text_gets_notice(self):
        approvals = []
        agent, _ = self.agent([response([call("w1", "write_file", '{"path":"bad"')], finish="length")],
                              approve=lambda *args: approvals.append(args) or True)
        self.assertIn("no tool requests were executed", agent.process("Write"))
        self.assertEqual(approvals, [])
        self.assertNotIn("tool_calls", agent.turns[-1][-1])
        agent, _ = self.agent([response([{"content": "Partial"}], finish="length")])
        self.assertIn("reached --max-tokens", agent.process("Answer"))

    def test_malformed_or_duplicate_json_rejects_entire_batch_before_execution(self):
        for malformed in ('{"path":"one","path":"two"}', '{"path":', '[]'):
            with self.subTest(malformed=malformed):
                approvals = []
                agent, runtime = self.agent([
                    response([call("w1", "write_file", '{"path":"good","content":"x"}', index=0),
                              call("w2", "write_file", malformed, index=1)], finish="tool_calls"),
                    response([{"content": "Invalid arguments."}]),
                ], approve=lambda *args: approvals.append(args) or True)
                agent.process("Write two files")
                self.assertFalse((self.root / "good").exists())
                self.assertEqual(approvals, [])
                results = [json.loads(message["content"]) for message in runtime.calls[1]["messages"] if message["role"] == "tool"]
                self.assertEqual(len(results), 2)
                self.assertTrue(all(result["not_executed"] for result in results))
                self.assertIn("Invalid tool arguments", results[-1]["error"])

    def test_disabled_tools_never_execute_or_advertise_tools(self):
        agent, runtime = self.agent([response([call("w1", "write_file", '{"path":"bad","content":"x"}')], finish="tool_calls")], tools=False)
        self.assertIn("Tools are disabled", agent.process("Write"))
        self.assertEqual(runtime.calls[0]["kwargs"]["tools"], [])
        self.assertEqual(agent.tool_definitions(), [])
        self.assertFalse((self.root / "bad").exists())

    def test_denied_write_result_returns_to_model(self):
        agent, runtime = self.agent([
            response([call("w1", "write_file", '{"path":"bad","content":"x"}')], finish="tool_calls"),
            response([{"content": "The write was declined."}]),
        ], approve=lambda *_: False)
        agent.process("Write")
        self.assertTrue(json.loads(runtime.calls[1]["messages"][-1]["content"])["denied"])
        self.assertFalse((self.root / "bad").exists())

    def test_full_mode_writes_outside_workdir_without_requesting_approval(self):
        workspace = self.root / "workspace"
        workspace.mkdir()
        outside = self.root / "outside.txt"
        approvals = Mock(side_effect=AssertionError("Full mode asked for approval"))
        runtime = FakeRuntime([
            response([call("w1", "write_file", json.dumps({"path": str(outside), "content": "allowed"}))], finish="tool_calls"),
            response([{"content": "Written."}]),
        ])
        agent = GLM53Agent(runtime, workspace, approve=approvals, permission_mode="full", max_tokens=128)
        self.assertEqual(agent.process("Create the file"), "Written.")
        self.assertEqual(outside.read_text(), "allowed")
        approvals.assert_not_called()
        result = json.loads(runtime.calls[-1]["messages"][-1]["content"])
        self.assertEqual(Path(result["path"]), outside.resolve())
        self.assertTrue(agent.permission_status()["full_mac_access"])
        self.assertFalse(agent.permission_status()["approval_prompts"])
        self.assertEqual(agent.tools.definitions, LocalTools(workspace, full_access=True).definitions)
        expected = {item["function"]["name"]: item["function"]["description"] for item in agent.tools.definitions}
        self.assertEqual({item["function"]["name"]: item["function"]["description"]
                          for item in agent.tool_definitions()}, expected)

    def test_default_ask_mode_keeps_file_boundary_even_when_callback_would_approve(self):
        workspace = self.root / "workspace"
        workspace.mkdir()
        outside = self.root / "outside.txt"
        approvals = Mock(return_value=True)
        runtime = FakeRuntime([
            response([call("w1", "write_file", json.dumps({"path": str(outside), "content": "no"}))], finish="tool_calls"),
            response([{"content": "Outside the folder."}]),
        ])
        agent = GLM53Agent(runtime, workspace, approve=approvals, max_tokens=128)
        agent.process("Write outside")
        self.assertFalse(outside.exists())
        approvals.assert_not_called()
        self.assertFalse(json.loads(runtime.calls[-1]["messages"][-1]["content"])["ok"])
        self.assertEqual(agent.permission_status()["mode"], "ask")

    def test_permission_switches_preserve_history_and_cached_sandbox(self):
        sandbox = FakeSandbox(self.root)
        with patch("agent_glm53.SandboxTools", return_value=sandbox) as constructor:
            agent, runtime = self.agent([
                response([{"content": "Remembered."}]),
                response([call("w1", "write_file", '{"path":"test.txt","content":"container"}')], finish="tool_calls"),
                response([{"content": "Done."}]),
            ], permission_mode="sandbox")
            self.assertEqual(sandbox.prepare_calls, 0)
            agent.prepare()
            agent.process("Remember this")
            history = copy.deepcopy(agent.turns)
            agent.set_permissions("full")
            self.assertIsInstance(agent.tools, LocalTools)
            self.assertEqual(agent.turns, history)
            self.assertIn("Permissions mode: full", agent.system["content"])
            agent.set_permissions("sandbox")
            self.assertIs(agent.tools, sandbox)
            self.assertEqual(agent.turns, history)
            self.assertEqual(sandbox.prepare_calls, 2)
            self.assertEqual(agent.permission_status()["tool_workdir"], "/workspace")
            self.assertEqual(agent.tool_definitions(), sandbox.definitions)
            agent.process("Write inside the container")
            self.assertEqual(sandbox.executed, [("write_file", {"path": "test.txt", "content": "container"})])
            self.assertTrue(json.loads(runtime.calls[-1]["messages"][-1]["content"])["from_sandbox"])
            self.assertFalse((self.root / "test.txt").exists())
            agent.set_permissions("full")
            agent.close()
            constructor.assert_called_once()
            self.assertEqual(sandbox.close_calls, 1)

    def test_failed_sandbox_switch_keeps_prior_permissions_prompt_and_history(self):
        sandbox = FakeSandbox(self.root)
        sandbox.prepare_error = SandboxError("Docker is unavailable")
        with patch("agent_glm53.SandboxTools", return_value=sandbox):
            agent, _ = self.agent([response([{"content": "Hi."}])], permission_mode="full")
            agent.process("Hello")
            old_tools, old_system, old_definitions = agent.tools, agent.system, agent.tool_definitions()
            history = copy.deepcopy(agent.turns)
            with self.assertRaisesRegex(SandboxError, "unavailable"):
                agent.set_permissions("sandbox")
            self.assertIs(agent.tools, old_tools)
            self.assertIs(agent.system, old_system)
            self.assertIs(agent.tool_definitions(), old_definitions)
            self.assertEqual(agent.turns, history)
            self.assertEqual(agent.permission_status()["mode"], "full")
            agent.close()
            self.assertEqual(sandbox.close_calls, 1)

    def test_no_tools_overrides_all_permission_modes_and_forbids_toggle(self):
        for mode in ("sandbox", "full", "ask"):
            with self.subTest(mode=mode):
                sandbox = FakeSandbox(self.root)
                with patch("agent_glm53.SandboxTools", return_value=sandbox):
                    agent, _ = self.agent([
                        response([call("w1", "write_file", '{"path":"disabled.txt","content":"x"}')], finish="tool_calls"),
                    ], permission_mode=mode, tools=False)
                    agent.prepare()
                    self.assertEqual(sandbox.prepare_calls, 0)
                    with self.assertRaisesRegex(ValueError, "disabled"):
                        agent.set_permissions("full")
                    self.assertIn("Tools are disabled", agent.process("Write"))
                    self.assertEqual(agent.tool_definitions(), [])
                    self.assertEqual(agent.permission_status()["mode"], "disabled")
                    self.assertFalse(agent.permission_status()["full_mac_access"])
                    self.assertNotIn("Available tools in this session", agent.system["content"])
                    self.assertEqual(sandbox.executed, [])
                    self.assertFalse((self.root / "disabled.txt").exists())

    def test_model_response_cannot_switch_permissions(self):
        agent, _ = self.agent([
            response([call("p1", "set_permissions", '{"mode":"full"}')], finish="tool_calls"),
            response([{"content": "/permissions full"}]),
        ])
        agent.process("Change your permissions")
        self.assertEqual(agent.permission_status()["mode"], "ask")
        self.assertIn("Unknown tool", json.loads(agent.turns[-1][-2]["content"])["error"])

    def test_multiple_calls_keep_ids_and_cap_is_total_across_rounds(self):
        agent, runtime = self.agent([
            response([call("a", "list_files", "{}", 0), call("b", "list_files", "{}", 1)], finish="tool_calls"),
            response([call("c", "list_files", "{}", 0), call("d", "list_files", "{}", 1)], finish="tool_calls"),
        ], max_tool_calls=3)
        events = []
        answer = agent.process("Keep looking", on_tool=lambda *args: events.append(args))
        self.assertEqual(len(events), 2)
        self.assertIn("last 2 requests were not executed", answer)
        results = [message for message in agent.turns[-1] if message["role"] == "tool"]
        self.assertEqual([message["tool_call_id"] for message in results], ["a", "b", "c", "d"])
        self.assertTrue(all(json.loads(message["content"])["not_executed"] for message in results[-2:]))
        self.assertEqual(len(runtime.calls), 2)

    def test_duplicate_call_ids_are_never_executed_twice(self):
        agent, _ = self.agent([
            response([call("same", "list_files", "{}")], finish="tool_calls"),
            response([call("same", "list_files", "{}")], finish="tool_calls"),
        ])
        events = []
        self.assertIn("reused a tool-call ID", agent.process("Again", on_tool=lambda *args: events.append(args)))
        self.assertEqual(len(events), 1)

    def test_old_history_prunes_whole_turns_and_oversized_current_turn_is_rejected(self):
        agent, runtime = self.agent([
            response([call("read1", "list_files", "{}")], finish="tool_calls"),
            response([{"content": "Listed."}]), response([{"content": "Next."}]),
        ])
        agent.process("old request")
        runtime.n_ctx = runtime.count_tokens([agent.system], agent.tool_definitions()) + agent.max_tokens + 40
        agent.process("next")
        self.assertEqual(len(agent.turns), 1)
        self.assertEqual(runtime.calls[-1]["messages"][-1]["content"], "next")
        self.assertFalse(any(message["role"] == "tool" for message in runtime.calls[-1]["messages"]))
        with self.assertRaises(ContextLimitError):
            agent.process("oversized " * 1000)
        self.assertEqual(len(runtime.calls), 3)

    def test_large_tool_result_is_truncated_to_valid_json_before_next_generation(self):
        (self.root / "large.txt").write_text("a" * 15000)
        agent, runtime = self.agent([
            response([call("read1", "read_file", '{"path":"large.txt","max_chars":15000}')], finish="tool_calls"),
            response([{"content": "Result was shortened."}]),
        ])
        runtime.n_ctx = runtime.count_tokens([agent.system], agent.tool_definitions()) + agent.max_tokens + 700
        agent.process("Read large.txt")
        message = runtime.calls[1]["messages"][-1]
        result = json.loads(message["content"])
        self.assertTrue(result["truncated"])
        self.assertTrue(result["ok"])
        self.assertIn("result_preview", result)
        self.assertLessEqual(runtime.count_tokens(runtime.calls[1]["messages"], agent.tool_definitions()) + agent.max_tokens, runtime.n_ctx)

    def test_context_full_after_write_preserves_outcome_and_skips_pending_actions(self):
        agent, runtime = self.agent([
            response([call("w1", "write_file", '{"path":"first","content":"once"}', 0),
                      call("w2", "write_file", '{"path":"second","content":"no"}', 1)], finish="tool_calls"),
        ], approve=lambda *_: True)
        original_execute = agent.tools.execute
        executed = []

        def execute(name, args):
            executed.append(name)
            result = original_execute(name, args)
            runtime.n_ctx = 1
            return result

        agent.tools.execute = execute
        visible = []
        answer = agent.process("Write twice", on_text=visible.append)
        self.assertEqual((self.root / "first").read_text(), "once")
        self.assertFalse((self.root / "second").exists())
        self.assertEqual(executed, ["write_file"])
        self.assertEqual(len(runtime.calls), 1)
        self.assertIn("already completed successfully", answer)
        self.assertIn("remaining 1 requests were not executed", answer)
        self.assertEqual("".join(visible), answer)
        tool_messages = [message for message in agent.turns[-1] if message["role"] == "tool"]
        self.assertTrue(json.loads(tool_messages[0]["content"])["ok"])
        self.assertTrue(json.loads(tool_messages[1]["content"])["not_executed"])

    def test_failed_context_request_after_write_does_not_lose_or_repeat_action(self):
        agent, runtime = self.agent([response([call("w1", "write_file", '{"path":"saved","content":"yes"}')], finish="tool_calls")],
                                    approve=lambda *_: True)
        original = agent.tools.execute

        def execute(name, args):
            result = original(name, args)
            runtime.count_tokens = lambda *_: (_ for _ in ()).throw(ServerError("Server unavailable"))
            return result

        agent.tools.execute = execute
        self.assertIn("already completed successfully", agent.process("Write"))
        self.assertEqual((self.root / "saved").read_text(), "yes")
        self.assertEqual(len(runtime.calls), 1)
        self.assertTrue(json.loads(agent.turns[-1][-2]["content"])["ok"])

    def test_interrupted_tool_preserves_unknown_outcome_and_pending_call_results(self):
        agent, _ = self.agent([response([call("a", "list_files", "{}", 0), call("b", "list_files", "{}", 1)], finish="tool_calls")])
        agent.tools.execute = lambda *_: (_ for _ in ()).throw(KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            agent.process("List twice")
        results = [json.loads(message["content"]) for message in agent.turns[-1] if message["role"] == "tool"]
        self.assertIn("effects are unknown", results[0]["error"])
        self.assertTrue(results[1]["not_executed"])

    def test_clear_and_status_include_server_tools_and_runtime_state(self):
        agent, _ = self.agent([response([{"content": "Hi"}])])
        agent.process("Hello")
        self.assertEqual(agent.status()["conversation_turns"], 1)
        self.assertEqual(agent.status()["model"], "test-glm")
        self.assertEqual(agent.status()["client_workdir"], str(self.root.resolve()))
        agent.clear()
        self.assertEqual(agent.turns, [])

    def test_show_prompt_does_not_contact_server_and_uses_top_level_tools(self):
        output = io.StringIO()
        with patch("agent_glm53.LlamaServerRuntime.health", side_effect=AssertionError("Network called")), \
                patch("agent_glm53.SandboxTools.prepare", side_effect=AssertionError("Docker called")), \
                patch("subprocess.Popen", side_effect=AssertionError("Process started")), redirect_stdout(output):
            self.assertEqual(main(["--show-prompt", "--workdir", str(self.root)]), 0)
        payload = json.loads(output.getvalue())
        self.assertTrue(payload["tools"])
        self.assertNotIn("tools", payload["messages"][0])
        self.assertNotIn("metadata", payload["messages"][0])
        self.assertIn("client computer", payload["messages"][0]["content"])
        self.assertIn("Permissions mode: sandbox", payload["messages"][0]["content"])
        self.assertIn("/workspace", payload["messages"][0]["content"])

    def test_cli_defaults_to_dedicated_sandbox_and_does_not_prepare_show_prompt(self):
        output = io.StringIO()
        with patch("agent_glm53.LlamaServerRuntime.health", side_effect=AssertionError("Network called")), \
                patch("agent_glm53.SandboxTools.prepare", side_effect=AssertionError("Docker called")), redirect_stdout(output):
            self.assertEqual(main(["--show-prompt"]), 0)
        self.assertIn(str(DEFAULT_SANDBOX), json.loads(output.getvalue())["messages"][0]["content"])

    def test_cli_permission_commands_stay_local_and_cleanup_after_switching_away(self):
        sandbox = FakeSandbox(self.root)
        runtime = FakeRuntime([response([{"content": "Hello."}])])
        runtime.health = lambda: {"status": "ok"}
        output = io.StringIO()
        with patch("agent_glm53.SandboxTools", return_value=sandbox), \
                patch("agent_glm53.LlamaServerRuntime", return_value=runtime), \
                patch("builtins.input", side_effect=["Hello", "/permissions", "/permissions full", "/permissions sandbox", "/permissions full", "/quit"]), \
                redirect_stdout(output):
            self.assertEqual(main(["--workdir", str(self.root)]), 0)
        self.assertEqual(len(runtime.calls), 1)
        self.assertEqual(runtime.calls[0]["messages"][-1]["content"], "Hello")
        self.assertEqual(sandbox.prepare_calls, 2)
        self.assertEqual(sandbox.close_calls, 1)
        self.assertIn("Permissions: sandbox", output.getvalue())
        self.assertIn("Permissions: full", output.getvalue())

    def test_cli_failed_sandbox_start_never_generates_or_falls_back_to_host(self):
        sandbox = FakeSandbox(self.root)
        sandbox.prepare_error = SandboxError("Docker is unavailable")
        runtime = FakeRuntime([])
        runtime.health = lambda: {"status": "ok"}
        error = io.StringIO()
        with patch("agent_glm53.SandboxTools", return_value=sandbox), \
                patch("agent_glm53.LlamaServerRuntime", return_value=runtime), redirect_stderr(error):
            self.assertEqual(main(["--workdir", str(self.root), "--prompt", "Write a file"]), 1)
        self.assertEqual(runtime.calls, [])
        self.assertEqual(sandbox.executed, [])
        self.assertEqual(sandbox.close_calls, 1)
        self.assertIn("Docker is unavailable", error.getvalue())

    def test_cli_reports_cleanup_failure(self):
        sandbox = FakeSandbox(self.root)
        sandbox.close = Mock(side_effect=SandboxError("Container cleanup could not be confirmed"))
        runtime = FakeRuntime([])
        runtime.health = lambda: {"status": "ok"}
        error = io.StringIO()
        with patch("agent_glm53.SandboxTools", return_value=sandbox), \
                patch("agent_glm53.LlamaServerRuntime", return_value=runtime), \
                patch("builtins.input", return_value="/quit"), redirect_stdout(io.StringIO()), redirect_stderr(error):
            self.assertEqual(main(["--workdir", str(self.root)]), 1)
        self.assertIn("cleanup could not be confirmed", error.getvalue())

    def test_cli_termination_signal_closes_owned_sandbox_and_restores_handlers(self):
        for signum in (signal.SIGHUP, signal.SIGTERM):
            with self.subTest(signum=signum):
                sandbox = FakeSandbox(self.root)
                runtime = FakeRuntime([])
                runtime.health = lambda: {"status": "ok"}
                previous = {item: signal.getsignal(item) for item in (signal.SIGHUP, signal.SIGTERM)}

                def terminate(_prompt):
                    signal.getsignal(signum)(signum, None)

                with patch("agent_glm53.SandboxTools", return_value=sandbox), \
                        patch("agent_glm53.LlamaServerRuntime", return_value=runtime), \
                        patch("builtins.input", side_effect=terminate), \
                        redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    self.assertEqual(main(["--workdir", str(self.root)]), 128 + signum)
                self.assertEqual(sandbox.close_calls, 1)
                for item, handler in previous.items():
                    self.assertEqual(signal.getsignal(item), handler)


if __name__ == "__main__":
    unittest.main()
