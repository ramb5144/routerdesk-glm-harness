#!/usr/bin/env python3
"""Live GLM-5.3 streaming/tool checks against an already running llama.cpp server.

This script performs inference and public web requests when run. It never starts
a model or cloud instance. Local writes and commands are limited to one exact
temporary-file write and one exact printf command. --help performs no requests.
"""

import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import time
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_glm53 import GLM53Agent
from glm_server import LlamaServerRuntime, ServerConfig, ServerError
from glm_prompts import DEFAULT_PROFILE, PROFILES


READ_ONLY_TOOLS = {"list_files", "read_file", "web_fetch", "web_search"}


def is_expected_write_path(workdir, value):
    """Allow spelling variants of the one intended file, never a different target."""
    if not isinstance(value, str) or not value or "\0" in value:
        return False
    try:
        candidate = (workdir / value).resolve()
        candidate.relative_to(workdir)
        return candidate == workdir / "GeneratedNote.txt"
    except (OSError, ValueError, RuntimeError):
        return False


class RecordingRuntime(LlamaServerRuntime):
    def __init__(self, config):
        super().__init__(config)
        self.generations = []

    def stream(self, *args, **kwargs):
        try:
            yield from super().stream(*args, **kwargs)
        finally:
            self.generations.append(copy.deepcopy(self.last_stats))


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--model", default="glm-5.3-flash")
    parser.add_argument("--ctx-size", type=int, default=8192, help="Must match the running server")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--reasoning-budget", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--profile", choices=PROFILES, default=DEFAULT_PROFILE)
    parser.add_argument("--skip-web", action="store_true", help="Skip public web-fetch and search checks")
    parser.add_argument("--output", type=Path, default=ROOT / "logs/smoke_glm53.json")
    args = parser.parse_args(argv)
    if not 0 < args.max_tokens < args.ctx_size:
        parser.error("--max-tokens must be positive and smaller than --ctx-size")
    if not 0 <= args.reasoning_budget < args.max_tokens:
        parser.error("--reasoning-budget must be nonnegative and smaller than --max-tokens")
    try:
        config = ServerConfig(
            base_url=args.base_url, model=args.model, n_ctx=args.ctx_size,
            timeout=args.timeout, api_key=os.environ.get("GLM_API_KEY"), reasoning_budget=args.reasoning_budget,
        )
    except ValueError as exc:
        parser.error(str(exc))
    output_path = args.output.expanduser().resolve()
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(), "passed": False,
        "server": config.base_url, "model": config.model, "context_tokens": config.n_ctx,
        "profile": args.profile, "max_tokens": args.max_tokens, "reasoning_budget": config.reasoning_budget,
        "temperature": args.temperature, "web_checks_skipped": args.skip_web,
        "checks": [], "approvals": [],
        "scope": "Live client/inference/tool smoke test. Does not validate model weights, general quality, or arbitrary tasks.",
    }
    save_report(output_path, report)
    started = time.monotonic()
    runtime = RecordingRuntime(config)
    try:
        report["health"] = runtime.health()
        if report["health"].get("status") != "ok":
            raise ServerError("The inference server is not ready.")
        with tempfile.TemporaryDirectory(prefix="glm53-smoke-") as directory:
            workdir = Path(directory).resolve()
            nonce = "VeRiFy-" + secrets.token_hex(8)
            write_content = "Written-" + secrets.token_hex(6)
            command_output = "CLI-" + secrets.token_hex(6)
            command = ["/usr/bin/printf", "%s", command_output]
            (workdir / "VerificationNote.txt").write_text(nonce + "\n", encoding="utf-8")
            report["client_temporary_workdir"] = str(workdir)
            report["expected"] = {"read_nonce": nonce, "write_content": write_content,
                                  "command_argv": command, "command_stdout": command_output}
            active_check = ""
            approved_actions = set()

            def approve(name, arguments):
                allowed = (
                    active_check == "approved_write" and name == "write_file" and is_expected_write_path(workdir, arguments.get("path"))
                    and arguments.get("content") == write_content and not arguments.get("overwrite", False)
                    and set(arguments) <= {"path", "content", "overwrite"}
                ) or (
                    active_check == "approved_command" and name == "run_command" and arguments.get("argv") == command
                    and 0 < arguments.get("timeout", 30) <= 30
                    and set(arguments) <= {"argv", "timeout"}
                )
                allowed = allowed and name not in approved_actions
                if allowed:
                    approved_actions.add(name)
                report["approvals"].append({"name": name, "arguments": copy.deepcopy(arguments), "approved": bool(allowed)})
                return bool(allowed)

            agent = GLM53Agent(runtime, workdir=workdir, approve=approve, max_tokens=args.max_tokens,
                               profile=args.profile, temperature=args.temperature)
            report["system_and_tools_tokens"] = runtime.count_tokens([agent.system], agent.tool_definitions())
            report["tool_names"] = [item["function"]["name"] for item in agent.tool_definitions()]
            observations = []
            original_execute = agent.tools.execute

            def execute(name, arguments):
                result = original_execute(name, arguments)
                observations.append({"name": name, "arguments": copy.deepcopy(arguments), "result": copy.deepcopy(result)})
                return result

            agent.tools.execute = execute

            def check(name, prompt, validate, reset=True):
                nonlocal active_check
                active_check = name
                if reset:
                    agent.clear()
                start_observations = len(observations)
                start_generations = len(runtime.generations)
                start_approvals = len(report["approvals"])
                tick = time.monotonic()
                chunks = []
                record = {"name": name, "prompt": prompt, "passed": False}
                report["checks"].append(record)
                print("\n[{}] ".format(name), end="", flush=True)

                def on_text(text):
                    chunks.append({"elapsed_seconds": time.monotonic() - tick, "text": text,
                                   "during_incomplete_stream": runtime.last_stats.get("stream_complete") is not True})
                    print(text, end="", flush=True)

                try:
                    answer = agent.process(prompt, on_text=on_text)
                    record["answer"] = answer
                    actual = observations[start_observations:]
                    approved = report["approvals"][start_approvals:]
                    # A failed read/list/web attempt can be followed by a valid
                    # recovery. Keep every result in the report, but require
                    # mutations/commands and all approval decisions to succeed.
                    blocking_tool_errors = [item for item in actual
                                            if item["result"].get("ok") is not True
                                            and item["name"] not in READ_ONLY_TOOLS]
                    all_approvals_ok = all(item["approved"] for item in approved)
                    record["passed"] = bool(validate(answer, actual, chunks) and not blocking_tool_errors and all_approvals_ok)
                    if not record["passed"]:
                        raise AssertionError("Live check failed: " + name + ". Inspect its recorded tool results and streamed response.")
                except BaseException as exc:
                    record["error"] = "{}: {}".format(type(exc).__name__, exc)
                    raise
                finally:
                    record.update(
                        elapsed_seconds=time.monotonic() - tick,
                        text_chunks=chunks,
                        tool_results=copy.deepcopy(observations[start_observations:]),
                        generations=copy.deepcopy(runtime.generations[start_generations:]),
                        approval_decisions=copy.deepcopy(report["approvals"][start_approvals:]),
                    )
                    save_report(output_path, report)
                    print()

            def results_named(actual, name):
                return [item["result"] for item in actual if item["name"] == name and item["result"].get("ok") is True]

            def cites_official_search_result(answer, actual):
                for result in results_named(actual, "web_search"):
                    for source in result.get("results", []):
                        url = source.get("url", "")
                        parts = urlsplit(url)
                        official = parts.hostname == "docs.python.org" or (
                            parts.hostname in {"python.org", "www.python.org"} and parts.path.startswith("/doc")
                        )
                        if official and url.rstrip("/") in answer:
                            return True
                return False

            check("streaming_text", "Reply with a short greeting in two sentences. Do not use tools.",
                  lambda answer, actual, chunks: bool(answer.strip()) and not actual
                  and len([chunk for chunk in chunks if chunk["during_incomplete_stream"]]) >= 2)
            check("list_files", "Use list_files to list the current working directory and name the text file you find.",
                  lambda answer, actual, _chunks: "VerificationNote.txt" in answer and any(
                      any(entry.get("name") == "VerificationNote.txt" for entry in result.get("entries", []))
                      for result in results_named(actual, "list_files")))
            read_prompt = "Use read_file to read VerificationNote.txt. Return the exact verification code stored in that file, preserving its case."
            if nonce in read_prompt:
                raise AssertionError("Verification nonce must not appear in the read prompt.")
            check("read_hidden_nonce", read_prompt,
                  lambda answer, actual, _chunks: nonce in answer and any(
                      result.get("path") == "VerificationNote.txt" and nonce in result.get("content", "")
                      for result in results_named(actual, "read_file")))
            check("conversation_memory", "Without using tools, repeat only the exact verification code you just read.",
                  lambda answer, actual, _chunks: nonce in answer and not actual, reset=False)
            check("approved_write", "Use write_file to create GeneratedNote.txt containing exactly {} with no newline. Do not overwrite an existing file.".format(write_content),
                  lambda _answer, actual, _chunks: any(result.get("path") == "GeneratedNote.txt" for result in results_named(actual, "write_file"))
                  and (workdir / "GeneratedNote.txt").is_file()
                  and (workdir / "GeneratedNote.txt").read_text(encoding="utf-8") == write_content)
            check("approved_command", "Use run_command with exactly this argv and timeout 10 seconds: {}. Report its exact stdout.".format(json.dumps(command)),
                  lambda answer, actual, _chunks: command_output in answer and any(
                      result.get("stdout") == command_output and result.get("returncode") == 0 and not result.get("timed_out")
                      for result in results_named(actual, "run_command")))
            if not args.skip_web:
                check("web_fetch", "Use web_fetch to read https://example.com and report its page title with the source URL.",
                      lambda answer, actual, _chunks: "Example Domain" in answer and "example.com" in answer and any(
                          result.get("title") == "Example Domain" and "example.com" in result.get("url", "")
                          for result in results_named(actual, "web_fetch")))
                check("web_search", "Use web_search to find the official Python documentation and provide its official URL from the search results.",
                      lambda answer, actual, _chunks: cites_official_search_result(answer, actual))
        report["passed"] = True
    except (Exception, KeyboardInterrupt) as exc:
        report["passed"] = False
        report["error"] = "{}: {}".format(type(exc).__name__, exc)
        print("\nLive smoke check failed: {}".format(exc), file=sys.stderr)
    finally:
        if "client_temporary_workdir" in report:
            report["temporary_workspace_removed_after_run"] = not Path(report["client_temporary_workdir"]).exists()
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        report["elapsed_seconds"] = time.monotonic() - started
        save_report(output_path, report)
    if not report["passed"]:
        print("Failure details: {}".format(output_path), file=sys.stderr)
        return 1
    print("All {} live checks passed. Report: {}".format(len(report["checks"]), output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
