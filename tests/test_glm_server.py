import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
import unittest
from unittest.mock import patch

import glm_server
from glm_server import LlamaServerRuntime, ServerConfig, ServerError


def event(delta=None, finish=None):
    return {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}


def encode_events(*items):
    return "".join("data: " + (item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)) + "\n\n"
                   for item in items).encode("utf-8")


class ServerFixture:
    def __enter__(self):
        fixture = self
        self.requests = []
        self.respond = lambda path, body: (200, "application/json", b'{"status":"ok"}')

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                self.handle_request()

            def do_POST(self):
                self.handle_request()

            def handle_request(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                body = json.loads(raw) if raw else None
                fixture.requests.append((self.path, body, dict(self.headers)))
                status, content_type, content = fixture.respond(self.path, body)
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.end_headers()
                try:
                    for chunk in content if isinstance(content, list) else [content]:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=lambda: self.server.serve_forever(poll_interval=0.01), daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:" + str(self.server.server_port)
        return self

    def __exit__(self, *_args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.fixture = ServerFixture().__enter__()
        self.addCleanup(self.fixture.__exit__)
        self.runtime = LlamaServerRuntime(ServerConfig(base_url=self.fixture.url + "/v1/"))
        self.messages = [{"role": "user", "content": "Hello"}]
        self.tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]

    def stream_response(self, content, content_type="text/event-stream"):
        self.fixture.respond = lambda *_: (200, content_type, content)

    def test_health_and_url_normalization(self):
        self.assertEqual(self.runtime.health(), {"status": "ok"})
        self.assertEqual(self.fixture.requests[0][0], "/health")
        self.assertEqual(self.runtime.n_ctx, 4096)
        self.assertEqual(ServerConfig(base_url=self.fixture.url + "/prefix/v1").base_url, self.fixture.url + "/prefix")

    def test_template_and_native_count_use_generation_settings_without_model_loading(self):
        self.fixture.respond = lambda path, body: (
            200, "application/json", json.dumps({"prompt": "<s>hello"} if path == "/apply-template" else {"input_tokens": 3}).encode()
        )
        self.assertEqual(self.runtime.render(self.messages, self.tools), "<s>hello")
        self.assertEqual(self.runtime.count_tokens(self.messages, self.tools), 3)
        template = self.fixture.requests[0][1]
        self.assertEqual(template["tools"], self.tools)
        self.assertTrue(template["add_generation_prompt"])
        self.assertTrue(template["chat_template_kwargs"]["enable_thinking"])
        self.assertFalse(template["parallel_tool_calls"])
        count_path, count_payload, _headers = self.fixture.requests[1]
        self.assertEqual(count_path, "/v1/chat/completions/input_tokens")
        self.assertEqual(count_payload, {key: value for key, value in template.items() if key != "add_generation_prompt"})
        self.assertEqual(count_payload["reasoning_budget_tokens"], 1024)

    def test_stream_preserves_fragmented_content_reasoning_and_tool_arguments(self):
        deltas = [
            {"role": "assistant", "reasoning_content": "Réfléchir"},
            {"content": "Checking."},
            {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"pa'}}]},
            {"tool_calls": [{"index": 0, "function": {"arguments": 'th":"a.txt"}'}}]},
        ]
        encoded = encode_events(*(event(delta) for delta in deltas), event(finish="tool_calls"),
                                {"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 9}, "timings": {"predicted_n": 9}}, "[DONE]")
        self.stream_response([encoded[i:i + 3] for i in range(0, len(encoded), 3)])
        self.assertEqual(list(self.runtime.stream(self.messages, self.tools)), deltas)
        path, payload, _headers = self.fixture.requests[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(payload["tools"], self.tools)
        self.assertEqual(payload["tool_choice"], "auto")
        self.assertFalse(payload["parallel_tool_calls"])
        self.assertEqual(payload["reasoning_budget_tokens"], 1024)
        self.assertEqual(payload["repeat_penalty"], 1.1)
        self.assertEqual(payload["repeat_last_n"], 256)
        self.assertEqual(self.runtime.last_finish_reason, "tool_calls")
        self.assertTrue(self.runtime.last_stats["stream_complete"])
        self.assertEqual(self.runtime.last_stats["usage"]["prompt_tokens"], 11)
        self.assertIsNotNone(self.runtime.last_stats["first_text_seconds"])

    def test_multiline_sse_comments_crlf_and_no_tools(self):
        data = (': keepalive\r\nevent: message\r\ndata: {"choices":\r\ndata: [{"delta":{"content":"hello"},"finish_reason":"stop"}]}\r\n\r\n'
                'data: [DONE]\r\n\r\n').encode()
        self.stream_response(data)
        self.assertEqual(list(self.runtime.stream(self.messages)), [{"content": "hello"}])
        self.assertNotIn("tools", self.fixture.requests[0][1])
        self.assertNotIn("tool_choice", self.fixture.requests[0][1])

    def test_length_finish_is_reported_without_claiming_successful_tool_call(self):
        self.stream_response(encode_events(event({"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]}),
                                           event(finish="length"), "[DONE]"))
        list(self.runtime.stream(self.messages, self.tools))
        self.assertEqual(self.runtime.last_finish_reason, "length")

    def test_http_failure_and_server_error_events_are_explicit(self):
        self.fixture.respond = lambda *_: (503, "application/json", b'{"error":{"message":"model loading"}}')
        with self.assertRaisesRegex(ServerError, "HTTP 503.*model loading"):
            self.runtime.health()
        self.stream_response(encode_events({"error": {"message": "context exceeded"}}))
        with self.assertRaisesRegex(ServerError, "context exceeded"):
            list(self.runtime.stream(self.messages))

    def test_disconnect_is_rejected_even_after_complete_tool_arguments(self):
        self.stream_response(encode_events(event({"tool_calls": [{"index": 0, "function": {"name": "read_file", "arguments": "{}"}}]}),
                                           event(finish="tool_calls")))
        with self.assertRaisesRegex(ServerError, "disconnected.*incomplete"):
            list(self.runtime.stream(self.messages, self.tools))
        self.assertFalse(self.runtime.last_stats["stream_complete"])

    def test_done_without_finish_reason_or_wrong_tool_finish_is_rejected(self):
        for content in (
            encode_events(event({"content": "partial"}), "[DONE]"),
            encode_events(event({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}), event(finish="stop"), "[DONE]"),
            encode_events(event(finish="tool_calls"), "[DONE]"),
        ):
            with self.subTest(content=content):
                self.stream_response(content)
                with self.assertRaises(ServerError):
                    list(self.runtime.stream(self.messages))
                self.assertFalse(self.runtime.last_stats["stream_complete"])

    def test_malformed_json_delta_and_event_are_rejected(self):
        for content in (
            b'data: not JSON\n\n', b'data: {"choices": []}\n\n', b'not-an-event\n\n',
            encode_events(event({"tool_calls": [{"function": {"arguments": "{}"}}]})),
            encode_events(event({"content": 9})),
        ):
            with self.subTest(content=content):
                self.stream_response(content)
                with self.assertRaises(ServerError):
                    list(self.runtime.stream(self.messages))

    def test_wrong_content_type_does_not_look_like_an_empty_answer(self):
        self.stream_response(b'{"choices":[]}', "application/json")
        with self.assertRaisesRegex(ServerError, "no SSE stream"):
            list(self.runtime.stream(self.messages))

    def test_payload_and_event_limits(self):
        with patch.object(glm_server, "MAX_JSON_BYTES", 20):
            with self.assertRaisesRegex(ValueError, "request exceeds"):
                list(self.runtime.stream(self.messages))
        self.assertEqual(self.fixture.requests, [])
        self.stream_response(encode_events(event({"content": "x" * 200})))
        with patch.object(glm_server, "MAX_EVENT_BYTES", 64):
            with self.assertRaisesRegex(ServerError, "size limit"):
                list(self.runtime.stream(self.messages))

    def test_token_count_and_template_response_validation(self):
        for payload in ({"prompt": None}, {"prompt": ["bad"]}, {"error": "template missing"}):
            self.fixture.respond = lambda *_, payload=payload: (200, "application/json", json.dumps(payload).encode())
            with self.assertRaises(ServerError):
                self.runtime.render(self.messages)
        for value in (True, -1, "12", None, 1.5):
            self.fixture.respond = lambda *_, value=value: (200, "application/json", json.dumps({"input_tokens": value}).encode())
            with self.subTest(value=value), self.assertRaisesRegex(ServerError, "invalid input_tokens"):
                self.runtime.count_tokens(self.messages)

    def test_api_key_header_and_repr(self):
        runtime = LlamaServerRuntime(ServerConfig(base_url=self.fixture.url, api_key="test-private-key"))
        runtime.health()
        self.assertEqual(self.fixture.requests[0][2]["Authorization"], "Bearer test-private-key")
        self.assertNotIn("test-private-key", repr(runtime.config))

    def test_connection_failure_and_read_timeout(self):
        def delayed(*_args):
            time.sleep(0.08)
            return 200, "application/json", b'{}'
        self.fixture.respond = delayed
        runtime = LlamaServerRuntime(ServerConfig(base_url=self.fixture.url, timeout=0.01))
        with self.assertRaisesRegex(ServerError, "Cannot connect.*timed out"):
            runtime.health()
        with patch.object(runtime._opener, "open", side_effect=ConnectionRefusedError("refused")):
            with self.assertRaisesRegex(ServerError, "Cannot connect.*refused"):
                runtime.health()

    def test_early_consumer_close_records_incomplete_stats(self):
        self.stream_response(encode_events(event({"content": "first"}), event({"content": "later"}), event(finish="stop"), "[DONE]"))
        stream = self.runtime.stream(self.messages)
        self.assertEqual(next(stream), {"content": "first"})
        stream.close()
        self.assertFalse(self.runtime.last_stats["stream_complete"])
        self.assertIsNone(self.runtime.last_finish_reason)

    def test_invalid_configuration_and_generation_values_fail_before_network(self):
        for kwargs in ({"base_url": "file:///tmp/model"}, {"base_url": "http://u:p@localhost"},
                       {"base_url": "http://localhost?query"}, {"n_ctx": True}, {"timeout": float("nan")},
                       {"reasoning_budget": -1}, {"api_key": "bad\nvalue"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ServerConfig(**kwargs)
        for kwargs in ({"max_tokens": 0}, {"max_tokens": True}, {"temperature": float("inf")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                list(self.runtime.stream(self.messages, **kwargs))
        self.assertEqual(self.fixture.requests, [])


if __name__ == "__main__":
    unittest.main()
