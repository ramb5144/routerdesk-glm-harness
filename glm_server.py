"""Bounded streaming client for a running llama.cpp server; never loads weights.

The server owns chat templating, tokenization, and native tool-call parsing.
This client preserves structured deltas so the agent can execute tools only
after a complete response, rather than searching generated prose for commands.
"""

from dataclasses import dataclass, field
import http.client
import json
import math
import time
from urllib import error, parse, request


MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_EVENT_BYTES = 1024 * 1024
MAX_STREAM_BYTES = 32 * 1024 * 1024


class ServerError(RuntimeError):
    """A server request failed or returned an incomplete/invalid response."""


@dataclass
class ServerConfig:
    base_url: str = "http://127.0.0.1:8080"
    model: str = "glm-5.3-flash"
    n_ctx: int = 4096
    timeout: float = 120
    api_key: str = field(default=None, repr=False)
    reasoning_budget: int = 1024

    def __post_init__(self):
        if not isinstance(self.base_url, str) or any(ord(c) < 33 or ord(c) == 127 for c in self.base_url):
            raise ValueError("Server URL must be an HTTP(S) URL without whitespace.")
        parts = parse.urlsplit(self.base_url)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError("Server URL must use HTTP or HTTPS and include a host.")
        if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
            raise ValueError("Server URL cannot contain credentials, a query, or a fragment.")
        try:
            parts.port
        except ValueError as exc:
            raise ValueError("Server URL has an invalid port.") from exc
        path = parts.path.rstrip("/")
        if path.endswith("/v1"):
            path = path[:-3]
        self.base_url = parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Model alias must be a nonempty string.")
        if type(self.n_ctx) is not int or self.n_ctx < 512:
            raise ValueError("Context size must be an integer of at least 512 tokens.")
        if type(self.timeout) not in (int, float) or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Server timeout must be a finite positive number of seconds.")
        if type(self.reasoning_budget) is not int or self.reasoning_budget < 0:
            raise ValueError("Reasoning budget must be a nonnegative integer.")
        if self.api_key is not None and (
            not isinstance(self.api_key, str) or any(ord(c) < 32 or ord(c) == 127 for c in self.api_key)
        ):
            raise ValueError("API key must be a string without control characters.")


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        # Do not forward workspace data or credentials to an unexpected host.
        return None


def _decode_json(data, description):
    try:
        result = json.loads(data)
    except (ValueError, UnicodeError) as exc:
        raise ServerError("{} returned invalid JSON.".format(description)) from exc
    if not isinstance(result, dict):
        raise ServerError("{} must return a JSON object.".format(description))
    if "error" in result:
        detail = result["error"]
        if isinstance(detail, dict):
            detail = detail.get("message", detail)
        raise ServerError("{}: {}".format(description, str(detail)[:1000]))
    return result


def _sse_events(response):
    """Read full UTF-8 SSE events despite arbitrary HTTP/TCP fragmentation."""
    data, event_bytes, total_bytes = [], 0, 0
    while True:
        line = response.readline(MAX_EVENT_BYTES + 1)
        if not line:
            raise ServerError("Generation stream disconnected before its [DONE] marker; response is incomplete.")
        total_bytes += len(line)
        event_bytes += len(line)
        if event_bytes > MAX_EVENT_BYTES or total_bytes > MAX_STREAM_BYTES:
            raise ServerError("Generation stream exceeded the response size limit.")
        try:
            text = line.decode("utf-8").rstrip("\r\n")
        except UnicodeDecodeError as exc:
            raise ServerError("Generation stream contained invalid UTF-8.") from exc
        if not text:
            if data:
                yield "\n".join(data)
            data, event_bytes = [], 0
        elif text.startswith("data:"):
            value = text[5:]
            data.append(value[1:] if value.startswith(" ") else value)
        elif text.startswith(":") or text.startswith(("event:", "id:", "retry:")):
            continue
        else:
            raise ServerError("Generation stream contained a malformed SSE field.")


def _validate_delta(delta):
    if not isinstance(delta, dict):
        raise ServerError("Generation stream returned an invalid delta.")
    for key in ("content", "reasoning_content", "role"):
        if delta.get(key) is not None and not isinstance(delta[key], str):
            raise ServerError("Generation delta {} must be text.".format(key))
    calls = delta.get("tool_calls")
    if calls is None:
        return
    if not isinstance(calls, list):
        raise ServerError("Generation delta tool_calls must be an array.")
    for call in calls:
        if not isinstance(call, dict) or type(call.get("index")) is not int or call["index"] < 0:
            raise ServerError("Streamed tool calls must have a nonnegative integer index.")
        for key in ("id", "type"):
            if key in call and not isinstance(call[key], str):
                raise ServerError("Streamed tool-call {} must be text.".format(key))
        function = call.get("function", {})
        if not isinstance(function, dict):
            raise ServerError("Streamed tool-call function must be an object.")
        for key in ("name", "arguments"):
            if key in function and not isinstance(function[key], str):
                raise ServerError("Streamed tool-call {} must be text.".format(key))


class LlamaServerRuntime:
    """Stateless HTTP transport; conversation and tool execution belong to the agent."""

    def __init__(self, config=None):
        self.config = config or ServerConfig()
        self.last_stats = {}
        self.last_finish_reason = None
        self._opener = request.build_opener(_NoRedirect())

    @property
    def n_ctx(self):
        return self.config.n_ctx

    def _request(self, path, payload=None, streaming=False):
        headers = {"Accept": "text/event-stream" if streaming else "application/json"}
        encoded = None
        if payload is not None:
            try:
                encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            except (ValueError, TypeError, UnicodeError) as exc:
                raise ValueError("Request must contain valid UTF-8 JSON values.") from exc
            if len(encoded) > MAX_JSON_BYTES:
                raise ValueError("Server request exceeds the {} MiB size limit.".format(MAX_JSON_BYTES // 1024**2))
            headers["Content-Type"] = "application/json"
        if self.config.api_key:
            headers["Authorization"] = "Bearer " + self.config.api_key
        req = request.Request(self.config.base_url + path, data=encoded, headers=headers)
        try:
            return self._opener.open(req, timeout=self.config.timeout)
        except error.HTTPError as exc:
            with exc:
                try:
                    body = exc.read(2048).decode("utf-8", errors="replace")
                except (OSError, http.client.HTTPException):
                    body = ""
            detail = " ".join(body.split())[:1000]
            raise ServerError("Server {} returned HTTP {}{}".format(
                path, exc.code, ": " + detail if detail else "."
            )) from None
        except (OSError, error.URLError, http.client.HTTPException) as exc:
            raise ServerError("Cannot connect to server {}: {}".format(self.config.base_url, exc)) from exc

    def _json(self, path, payload=None):
        try:
            with self._request(path, payload) as response:
                data = response.read(MAX_JSON_BYTES + 1)
        except (OSError, http.client.HTTPException) as exc:
            raise ServerError("Server {} response failed: {}".format(path, exc)) from exc
        if len(data) > MAX_JSON_BYTES:
            raise ServerError("Server {} response exceeds the size limit.".format(path))
        return _decode_json(data, "Server " + path)

    def health(self):
        return self._json("/health")

    def _chat_payload(self, messages, tools):
        if not isinstance(messages, list) or any(not isinstance(item, dict) for item in messages):
            raise ValueError("Messages must be a list of message objects.")
        if tools is not None and (not isinstance(tools, list) or any(not isinstance(item, dict) for item in tools)):
            raise ValueError("Tools must be a list of tool definitions.")
        payload = {
            "model": self.config.model, "messages": messages,
            "chat_template_kwargs": {"enable_thinking": True},
            "reasoning_budget_tokens": self.config.reasoning_budget,
        }
        if tools:
            payload.update(tools=tools, tool_choice="auto", parallel_tool_calls=False)
        return payload

    def render(self, messages, tools=None):
        payload = self._chat_payload(messages, tools)
        payload["add_generation_prompt"] = True
        result = self._json("/apply-template", payload)
        if not isinstance(result.get("prompt"), str):
            raise ServerError("Server /apply-template returned no prompt string.")
        return result["prompt"]

    def count_tokens(self, messages, tools=None):
        # Use the inference route's own chat parsing and special-token policy.
        # Separately rendering and tokenizing risks omitting an automatic BOS.
        result = self._json("/v1/chat/completions/input_tokens", self._chat_payload(messages, tools))
        count = result.get("input_tokens")
        if type(count) is not int or count < 0:
            raise ServerError("Server token-count endpoint returned an invalid input_tokens value.")
        return count

    def stream(self, messages, tools=None, max_tokens=2048, temperature=0.6):
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer.")
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Temperature must be finite and nonnegative.")
        payload = self._chat_payload(messages, tools)
        payload.update(
            stream=True, max_tokens=max_tokens, temperature=temperature,
            stream_options={"include_usage": True},
            repeat_penalty=1.1, repeat_last_n=256,
        )
        self.last_finish_reason = None
        self.last_stats = {}
        started, first_text, first_delta = time.monotonic(), None, None
        completed, saw_tool_calls = False, False
        usage, timings = {}, {}
        try:
            with self._request("/v1/chat/completions", payload, streaming=True) as response:
                if response.headers.get_content_type() != "text/event-stream":
                    raise ServerError("Server returned no SSE stream (expected text/event-stream).")
                for event in _sse_events(response):
                    if event == "[DONE]":
                        if self.last_finish_reason is None:
                            raise ServerError("Generation ended without a finish reason; response is incomplete.")
                        if saw_tool_calls and self.last_finish_reason not in {"tool_calls", "length"}:
                            raise ServerError("Tool calls ended without a tool_calls finish reason; nothing should execute.")
                        if self.last_finish_reason == "tool_calls" and not saw_tool_calls:
                            raise ServerError("Generation claimed tool_calls completion without returning any tool calls.")
                        completed = True
                        break
                    item = _decode_json(event, "Generation stream")
                    for key, destination in (("usage", usage), ("timings", timings)):
                        if item.get(key) is not None:
                            if not isinstance(item[key], dict):
                                raise ServerError("Generation stream {} must be an object.".format(key))
                            destination.update(item[key])
                    choices = item.get("choices")
                    if not isinstance(choices, list) or len(choices) > 1:
                        raise ServerError("Generation stream must contain one choice (or final usage).")
                    if not choices:
                        if not (item.get("usage") or item.get("timings")):
                            raise ServerError("Generation stream contains neither a choice nor usage.")
                        continue
                    choice = choices[0]
                    if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                        raise ServerError("Generation stream returned an invalid choice.")
                    delta = choice.get("delta", {})
                    _validate_delta(delta)
                    if self.last_finish_reason is not None:
                        raise ServerError("Generation stream sent a choice after its finish reason.")
                    finish_reason = choice.get("finish_reason")
                    if finish_reason is not None:
                        if finish_reason not in {"stop", "length", "tool_calls", "content_filter"}:
                            raise ServerError("Generation stream returned an unsupported finish reason.")
                        self.last_finish_reason = finish_reason
                    if delta:
                        if first_delta is None:
                            first_delta = time.monotonic() - started
                        if delta.get("content") and first_text is None:
                            first_text = time.monotonic() - started
                        saw_tool_calls |= bool(delta.get("tool_calls"))
                        yield delta
        except (OSError, http.client.HTTPException) as exc:
            raise ServerError("Generation stream failed before completion: {}".format(exc)) from exc
        finally:
            self.last_stats = {
                "total_seconds": time.monotonic() - started,
                "first_delta_seconds": first_delta, "first_text_seconds": first_text,
                "finish_reason": self.last_finish_reason, "stream_complete": completed,
                "usage": usage, "timings": timings,
            }
