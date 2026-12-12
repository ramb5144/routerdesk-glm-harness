"""One resident Metal model, native GLM messages, and streaming output.

Importing this module does not initialize Metal or load model weights.
"""

from dataclasses import dataclass
import fcntl
import logging
import os
from pathlib import Path
import re
import subprocess
import time


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "downloads/glm-4-9b-chat/gguf/glm-4-9b-chat-Q5_K_M.gguf"
LOCK_PATH = ROOT / ".glm-model.lock"
STOP = ["<|user|>", "<|observation|>", "<|assistant|>", "<|endoftext|>", "<eop>"]
NATIVE_MARKERS = re.compile(r"<\|[^<>\n]{1,64}\|>|<sop>|<eop>|\[(?:gMASK|sMASK|MASK)\]")


def escape_native_markers(text):
    """Keep literal markers in fetched/file content from becoming chat boundaries.

    JSON unicode escapes remain valid inside serialized tool observations. The
    template alone supplies actual special tokens; message bodies are data.
    """
    return NATIVE_MARKERS.sub(
        lambda match: (r"\u003c" if match.group()[0] == "<" else r"\u005b") + match.group()[1:],
        text,
    )


@dataclass
class RuntimeConfig:
    model_path: Path = DEFAULT_MODEL
    n_ctx: int = 4096
    n_threads: int = 4
    flash_attn: bool = True
    n_batch: int = 512
    n_ubatch: int = 256
    verbose: bool = False

    def __post_init__(self):
        self.model_path = Path(self.model_path).expanduser().resolve()
        if not 512 <= self.n_ctx <= 32768:
            raise ValueError("Context size must be between 512 and 32768 tokens.")
        if self.n_threads < 1 or self.n_batch < 1 or self.n_ubatch < 1:
            raise ValueError("Thread and batch sizes must be positive.")


class ModelLease:
    """Prevent duplicate weights; the OS releases this lock after a crash."""

    def __init__(self, path=LOCK_PATH):
        self.path = Path(path)
        self.handle = None

    def __enter__(self):
        if self.handle is not None:
            raise RuntimeError("This model lease is already open.")
        self.handle = self.path.open("a+")
        try:
            fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.handle.seek(0)
            owner = self.handle.read().strip() or "unknown"
            self.handle.close()
            self.handle = None
            raise RuntimeError(
                "GLM is already running (PID {}). Use its terminal or exit it "
                "with /quit before starting another copy.".format(owner)
            ) from None
        try:
            self.handle.seek(0)
            self.handle.truncate()
            self.handle.write(str(os.getpid()))
            self.handle.flush()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        if self.handle is not None:
            fcntl.flock(self.handle, fcntl.LOCK_UN)
            self.handle.close()
            self.handle = None


def mapped_model_processes(model_path):
    """Find existing mappings of this exact file, including legacy launchers.

    The lease remains the atomic guard for cooperating launchers. This narrow
    preflight also catches older processes which never acquire that lease.
    Ordinary file reads are excluded; unavailable process inspection is optional.
    """
    try:
        result = subprocess.run(
            ["lsof", "-nP", "-Fpf", "--", str(model_path)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, timeout=2, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode not in (0, 1):
        return []
    owners = set()
    current_pid = os.getpid()
    owner = None
    for field in result.stdout.splitlines():
        if field.startswith("p"):
            value = field[1:]
            owner = int(value) if value.isdecimal() and int(value) > 0 else None
        elif field in {"ftxt", "fmem"} and owner is not None and owner != current_pid:
            owners.add(owner)
    return sorted(owners)


def power_notice():
    """Report active Low Power Mode without changing system preferences."""
    try:
        battery = subprocess.check_output(["pmset", "-g", "batt"], text=True, timeout=2)
        if "'Battery Power'" not in battery:
            return ""
        settings = subprocess.check_output(["pmset", "-g", "custom"], text=True, timeout=2)
        section = settings.split("Battery Power:", 1)[1].split("AC Power:", 1)[0]
        if any(line.split() == ["lowpowermode", "1"] for line in section.splitlines()):
            return "Low Power Mode is active on battery. Plug in or disable it for maximum speed."
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    return ""


class GLMRuntime:
    def __init__(self, config=None):
        self.config = config or RuntimeConfig()
        self.llm = None
        self.template = None
        self.lease = None
        self.last_stats = {}
        self.last_finish_reason = None

    @property
    def n_ctx(self):
        return self.config.n_ctx

    def __enter__(self):
        if self.llm is not None or self.lease is not None:
            raise RuntimeError("This GLM runtime is already open.")
        if not self.config.model_path.is_file():
            raise FileNotFoundError("Model not found: {}".format(self.config.model_path))
        lease = ModelLease()
        lease.__enter__()
        self.lease = lease
        try:
            owners = mapped_model_processes(self.config.model_path)
            if owners:
                raise RuntimeError(
                    "This model file is already memory-mapped by PID(s) {}. "
                    "Close the existing model process (use /quit in its terminal) "
                    "before starting another copy.".format(", ".join(map(str, owners)))
                )
            logging.getLogger("llama-cpp-python").setLevel(
                logging.DEBUG if self.config.verbose else logging.ERROR
            )
            from llama_cpp import Llama, llama_cpp
            from jinja2.sandbox import ImmutableSandboxedEnvironment

            if not llama_cpp.llama_supports_gpu_offload():
                raise RuntimeError("This llama-cpp-python build has no GPU offload support. Install a Metal build.")
            cfg = self.config
            self.llm = Llama(
                model_path=str(cfg.model_path), n_gpu_layers=-1,
                n_ctx=cfg.n_ctx, n_threads=cfg.n_threads,
                n_threads_batch=cfg.n_threads, n_batch=cfg.n_batch,
                n_ubatch=cfg.n_ubatch, flash_attn=cfg.flash_attn,
                use_mmap=True, seed=42, verbose=cfg.verbose,
            )
            template = self.llm.metadata.get("tokenizer.chat_template", "")
            if "[gMASK]<sop>" not in template or "metadata" not in template:
                raise ValueError("This launcher requires the native GLM-4-9B chat template.")
            self.template = ImmutableSandboxedEnvironment().from_string(template)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        llm, self.llm = self.llm, None
        self.template = None
        try:
            if llm is not None:
                llm.close()
        finally:
            if self.lease is not None:
                self.lease.__exit__(None, None, None)
                self.lease = None

    def render(self, messages):
        if self.template is None:
            raise RuntimeError("Open GLMRuntime with a with statement before use.")
        safe_messages = [dict(message, content=escape_native_markers(message.get("content", "")))
                         for message in messages]
        return self.template.render(messages=safe_messages, add_generation_prompt=True)

    def count_tokens(self, messages):
        return len(self.llm.tokenize(self.render(messages).encode("utf-8"), add_bos=False, special=True))

    def stream(self, messages, max_tokens=384, temperature=0.2):
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive.")
        tokens = self.llm.tokenize(self.render(messages).encode("utf-8"), add_bos=False, special=True)
        if len(tokens) + max_tokens > self.n_ctx:
            raise ValueError(
                "Prompt needs {} tokens plus {} for the answer; context is {}. "
                "Use /clear, a shorter request, or a larger --ctx-size.".format(len(tokens), max_tokens, self.n_ctx)
            )
        self.last_stats = {}
        self.last_finish_reason = None
        start = time.perf_counter()
        first_text = None
        text_parts = []
        stream = self.llm.create_completion(
            prompt=tokens, max_tokens=max_tokens, temperature=temperature,
            top_p=0.9, repeat_penalty=1.05, stop=STOP, stream=True,
        )
        try:
            for chunk in stream:
                choice = chunk["choices"][0]
                if choice.get("finish_reason"):
                    self.last_finish_reason = choice["finish_reason"]
                part = choice["text"]
                if part:
                    if first_text is None:
                        first_text = time.perf_counter() - start
                    text_parts.append(part)
                    yield part
        finally:
            stream.close()
            elapsed = time.perf_counter() - start
            # Text retokenization is an estimate, so do not label it decode t/s.
            text_tokens = len(self.llm.tokenize("".join(text_parts).encode("utf-8"), add_bos=False))
            self.last_stats = {
                "prompt_tokens": len(tokens), "output_tokens_estimate": text_tokens,
                "first_text_seconds": first_text, "total_seconds": elapsed,
                "finish_reason": self.last_finish_reason,
            }
