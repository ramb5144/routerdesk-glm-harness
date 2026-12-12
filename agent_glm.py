#!/usr/bin/env python3
"""Streaming local GLM chat with a bounded native tool-call loop."""

import argparse
import json
from pathlib import Path
import sys

from glm_tools import LocalTools
from glm_prompts import DEFAULT_PROFILE, PROFILES, adapt_profile


SYSTEM_PROMPT = """You are a helpful local coding assistant. Answer clearly and concisely.
You have working web access through web_fetch (read a public URL) and web_search
(find public sources). These tools access the internet even though inference is local.
Describe your capabilities using the supplied tools, not your pretrained limitations.
For current facts, use web tools and cite the returned source URLs. Report access
errors honestly; never invent retrieved content or claim a failed request succeeded.
Use tools when you need to inspect files or run a command; never invent tool results.
For a tool call, put its exact name in assistant metadata, then a newline and one
JSON object containing its arguments. Tool results arrive in observation messages.
Read, list, and web tools run automatically. Writes and commands require user approval.
Commands use an argv array without shell expansion. Command execution is not a sandbox.
When approval is denied, respect the denial and explain what remains undone.
Use relative file paths within the working directory. Keep tool output requests small.
After receiving results, continue the task or give the final answer.
"""


class ContextLimitError(ValueError):
    """The current user turn cannot fit alongside the response budget."""


def _json_object(text):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate argument key: " + key)
            result[key] = value
        return result

    value = json.loads(text, object_pairs_hook=unique_keys)
    if not isinstance(value, dict):
        raise ValueError("Tool arguments must be one JSON object.")
    return value


class GLMAgent:
    """A model chooses tools; observations are returned to the same conversation."""

    def __init__(self, runtime, workdir=None, approve=None, tools=True,
                 max_tokens=384, max_tool_rounds=6, profile=DEFAULT_PROFILE):
        if max_tokens < 1 or max_tool_rounds < 1:
            raise ValueError("Token and tool-round limits must be positive.")
        self.runtime = runtime
        self.tools = LocalTools(workdir or Path.cwd(), approve=approve)
        self.tools_enabled = tools
        self.max_tokens = max_tokens
        self.max_tool_rounds = max_tool_rounds
        self.turns = []
        content = SYSTEM_PROMPT if tools else "You are a helpful local assistant. Answer clearly and concisely."
        content, self.tools.definitions = adapt_profile(
            profile, content, self.tools.definitions, tools_enabled=tools
        )
        self.profile = profile
        content += "\nWorking directory: " + str(self.tools.workdir)
        self.system = {"role": "system", "content": content, "metadata": ""}
        if tools:
            # GLM-4's embedded template reads tools from a message, not top-level kwargs.
            self.system["tools"] = self.tools.definitions

    def clear(self):
        self.turns.clear()

    def tool_definitions(self):
        return self.system.get("tools", [])

    def status(self):
        config = getattr(self.runtime, "config", None)
        model = getattr(config, "model_path", None)
        return {
            "profile": self.profile,
            "model": str(model) if model is not None else "not loaded",
            "context_tokens": self.runtime.n_ctx,
            "system_and_tools_tokens": self.runtime.count_tokens([self.system]),
            "tools": [item["function"]["name"] for item in self.tool_definitions()],
            "conversation_turns": len(self.turns),
            "workdir": str(self.tools.workdir),
        }

    def _messages(self):
        return [self.system] + [message for turn in self.turns for message in turn]

    def _fits(self, extra=None):
        messages = self._messages() + (extra or [])
        return self.runtime.count_tokens(messages) + self.max_tokens <= self.runtime.n_ctx

    def _fit_history(self):
        while not self._fits() and len(self.turns) > 1:
            self.turns.pop(0)
        if not self._fits():
            raise ContextLimitError(
                "This turn exceeds the context budget. Use a shorter prompt, /clear, "
                "a smaller --max-tokens value, or a larger --ctx-size."
            )

    def _observation(self, result):
        encoded = json.dumps(result, ensure_ascii=False)
        observation = {"role": "observation", "metadata": "", "content": encoded}
        # Remove complete old turns first; never detach a tool result from its call.
        while not self._fits([observation]) and len(self.turns) > 1:
            self.turns.pop(0)
        if self._fits([observation]):
            return observation
        limit = min(len(encoded), 8000)
        while limit >= 64:
            observation["content"] = json.dumps({
                "truncated": True,
                "note": "Tool output shortened to fit context; request a smaller result if needed.",
                "result_preview": encoded[:limit],
            }, ensure_ascii=False)
            if self._fits([observation]):
                return observation
            limit //= 2
        raise ContextLimitError("No room for the tool result. Use /clear or a larger --ctx-size.")

    def _generate(self, on_text):
        names = {tool["function"]["name"] for tool in self.tools.definitions} if self.tools_enabled else set()
        pending, body, name = "", [], None
        deciding = True
        decoder = json.JSONDecoder()

        def emit(text):
            if text:
                body.append(text)
                if on_text is not None:
                    on_text(text)

        stream = self.runtime.stream(self._messages(), max_tokens=self.max_tokens, temperature=0.2)
        try:
            for chunk in stream:
                if not chunk:
                    continue
                if not deciding:
                    if name is not None:
                        body.append(chunk)
                    else:
                        emit(chunk)
                else:
                    pending += chunk
                    if "\n" in pending:
                        header, rest = pending.split("\n", 1)
                        if header.strip() in names:
                            name = header.strip()
                            body.append(rest)
                        else:
                            emit(rest if not header else pending)
                        deciding = False
                    elif not any(tool.startswith(pending) or tool == pending.rstrip() for tool in names):
                        emit(pending)
                        deciding = False
                if name is not None:
                    arguments = "".join(body).lstrip()
                    if arguments.startswith("{"):
                        try:
                            _, end = decoder.raw_decode(arguments)
                        except ValueError:
                            continue
                        # Yield control as soon as the call is complete. Some GLM
                        # generations invent a result after JSON instead of stopping.
                        return name, arguments[:end]
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()
        if deciding:
            if pending.strip() in names:
                name = pending.strip()
            else:
                emit(pending)
        return name, "".join(body)

    def process(self, user_input, on_text=None, on_tool=None):
        if not user_input.strip():
            return ""
        self.turns.append([{"role": "user", "metadata": "", "content": user_input}])
        for round_index in range(self.max_tool_rounds + 1):
            self._fit_history()
            name, body = self._generate(on_text)
            if name is None:
                if getattr(self.runtime, "last_finish_reason", None) == "length":
                    notice = "\n[Response reached --max-tokens; increase it for longer answers.]"
                    body += notice
                    if on_text:
                        on_text(notice)
                self.turns[-1].append({"role": "assistant", "metadata": "", "content": body})
                return body
            if round_index == self.max_tool_rounds:
                answer = "Stopped after {} tool calls. Ask me to continue if more work is needed.".format(self.max_tool_rounds)
                self.turns[-1].append({"role": "assistant", "metadata": "", "content": answer})
                if on_text:
                    on_text(answer)
                return answer
            self.turns[-1].append({"role": "assistant", "metadata": name, "content": body})
            tool_ran = False
            try:
                if getattr(self.runtime, "last_finish_reason", None) == "length":
                    raise ValueError("Tool call reached the token limit; nothing was executed. Retry a shorter call.")
                arguments = _json_object(body)
            except (ValueError, TypeError) as error:
                result = {"ok": False, "error": "Invalid tool arguments: " + str(error)}
            else:
                if on_tool:
                    on_tool(name, arguments)
                result = self.tools.execute(name, arguments)
                tool_ran = True
            try:
                observation = self._observation(result)
            except ContextLimitError:
                fields = ("ok", "error", "denied", "path", "characters_written", "returncode", "timed_out")
                summary = {key: result[key] for key in fields if key in result}
                if "error" in summary:
                    summary["error"] = str(summary["error"])[:512]
                summary["context_limit"] = True
                self.turns[-1].append({"role": "observation", "metadata": "",
                                       "content": json.dumps(summary, ensure_ascii=False)})
                if result.get("denied"):
                    outcome = "The {} request was declined; no action was taken.".format(name)
                elif not tool_ran:
                    outcome = "The {} call was rejected before execution.".format(name)
                elif result.get("ok"):
                    outcome = "The {} tool already ran and completed successfully.".format(name)
                else:
                    outcome = "The {} tool already ran and reported a failure.".format(name)
                answer = (outcome + " Context is full, so I stopped before another model response. "
                          "Use /clear or restart with a larger --ctx-size before continuing.")
                self.turns[-1].append({"role": "assistant", "metadata": "", "content": answer})
                if on_text:
                    on_text(answer)
                return answer
            self.turns[-1].append(observation)
        raise AssertionError("Unreachable tool-loop state")


def approve_tool(name, arguments):
    """Show the concrete action before asking for write/command permission."""
    print("\nApproval required for {}:".format(name))
    print(json.dumps(arguments, indent=2, ensure_ascii=False))
    try:
        return input("Allow this action? [y/N] ").strip().lower() in {"y", "yes"}
    except EOFError:
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", help="Run one prompt and exit")
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument("--model", type=Path, help="Path to a GLM-4 GGUF model")
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--no-tools", action="store_true")
    parser.add_argument("--no-flash-attn", action="store_true")
    parser.add_argument("--profile", choices=PROFILES, default=DEFAULT_PROFILE,
                        help="Prompt profile (default: compact Astra-inspired local adaptation)")
    parser.add_argument("--show-prompt", action="store_true",
                        help="Print the configured system message and tool schemas without loading GLM")
    args = parser.parse_args(argv)
    if args.max_tokens < 1 or args.max_tokens >= args.ctx_size:
        parser.error("--max-tokens must be positive and smaller than --ctx-size")
    if args.threads < 1:
        parser.error("--threads must be positive")

    if args.show_prompt:
        try:
            agent = GLMAgent(None, args.workdir, tools=not args.no_tools,
                             max_tokens=args.max_tokens, profile=args.profile)
            print(json.dumps(agent.system, indent=2, ensure_ascii=False))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return 0

    # Lazy import keeps help and tool-only tests independent of inference libraries.
    from glm_runtime import GLMRuntime, RuntimeConfig, power_notice
    config_args = dict(n_ctx=args.ctx_size, n_threads=args.threads,
                       flash_attn=not args.no_flash_attn)
    if args.model is not None:
        config_args["model_path"] = args.model
    try:
        config = RuntimeConfig(**config_args)
        notice = power_notice()
        if notice:
            print(notice, flush=True)
        print("Loading local GLM from {}…".format(config.model_path), flush=True)
        with GLMRuntime(config) as runtime:
            agent = GLMAgent(runtime, args.workdir, approve=approve_tool,
                             tools=not args.no_tools, max_tokens=args.max_tokens, profile=args.profile)

            def run(prompt):
                print("GLM: ", end="", flush=True)
                agent.process(prompt,
                              on_text=lambda text: print(text, end="", flush=True),
                              on_tool=lambda name, _: print("\n[tool: {}]".format(name), flush=True))
                print()

            if args.prompt is not None:
                run(args.prompt)
                return 0
            print("Ready ({}). /tools lists tools; /prompt shows the loaded prompt.".format(args.profile))
            print("/status shows configuration; /clear resets history; /quit exits.")
            if not args.no_tools:
                print("Tools: " + ", ".join(tool["function"]["name"] for tool in agent.tool_definitions()))
                print("File tools stay inside {}. Approved commands are not sandboxed.".format(agent.tools.workdir))
            while True:
                try:
                    prompt = input("\nYou: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if prompt == "/quit":
                    break
                if prompt == "/clear":
                    agent.clear()
                    print("History cleared.")
                elif prompt == "/tools":
                    print(json.dumps(agent.tool_definitions(), indent=2, ensure_ascii=False))
                elif prompt == "/prompt":
                    print(runtime.render([agent.system]))
                elif prompt == "/status":
                    print(json.dumps(agent.status(), indent=2, ensure_ascii=False))
                elif prompt:
                    try:
                        run(prompt)
                    except (ValueError, OSError) as error:
                        print("\nError: {}".format(error), file=sys.stderr)
                    except KeyboardInterrupt:
                        print("\nInterrupted. /clear starts a fresh conversation.")
    except (ValueError, OSError, RuntimeError) as error:
        print("Error: {}".format(error), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
