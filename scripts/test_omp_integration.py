#!/usr/bin/env python3
"""
End-to-end Oh My Pi (`omp`) and HTTP/SSE API integration harness (S1-S8).

Validates scenarios S1-S8 across all 3 API protocols:
  - openai-completions  (POST /v1/chat/completions)
  - openai-responses    (POST /v1/responses, /v1/responses/input_tokens, /v1/responses/compact, /v1/conversations/*)
  - anthropic-messages  (POST /v1/messages, /v1/messages/count_tokens)

Runs every `omp` command inside an isolated temporary HOME / profile directory
so the user's real `~/.omp` is never read or modified.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

PROTOCOLS: tuple[str, ...] = (
    "openai-completions",
    "openai-responses",
    "anthropic-messages",
)
SCENARIO_IDS: tuple[str, ...] = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8")

PROVIDER_BY_PROTOCOL: dict[str, str] = {
    "openai-completions": "local-oai-comp",
    "openai-responses": "local-oai-resp",
    "anthropic-messages": "local-ant-msg",
}
DISCOVERY_PROVIDER_BY_PROTOCOL: dict[str, str] = {
    "openai-completions": "disc-oai-comp",
    "openai-responses": "disc-oai-resp",
    "anthropic-messages": "disc-ant-msg",
}

# Exact regex mirror of omp `pi-ai/src/error/flags.ts` overflow detection.
OVERFLOW_CODE_RE = re.compile(
    r"^(?:context_length_exceeded|context_window_exceeded|model_context_window_exceeded)$"
)
OVERFLOW_TEXT_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"prompt is too long",
        r"input is too long for requested model",
        r"exceeds the context window",
        r"input token count.*exceeds the maximum",
        r"maximum prompt length is \d+",
        r"reduce the length of the messages",
        r"maximum context length is \d+ tokens",
        r"exceeds the available context size",
        r"\bprompt\s*\(\s*\d+\s+tokens\s*\)\s*\+\s*max\s+tokens\s*\(\s*\d+\s*\)\s+exceeds\s+the\s+context\s*\(\s*\d+\s*\)",
        r"\bprompt\s*\(\s*\d+\s+tokens\s*\)\s+leaves\s+no\s+room\s+to\s+answer\s+in\s+the\s+context\s*\(\s*\d+\s*\)",
        r"requested tokens?.*exceed.*context (window|length|size)",
        r"context (window|length|size).*(exceeded|overflow|too small)",
        r"(prompt|input).*(too long|too large).*(context|n_ctx)",
        r"requested tokens?.*(exceeds?|greater than).*(n_ctx|context)",
        r"greater than the context length",
        r"context window exceeds limit",
        r"exceeded model token limit",
        r"context[_ ]length[_ ]exceeded",
        r"too many tokens",
        r"token limit exceeded",
        r"request_too_large[^\n]*\btokens?\b",
        r"\btokens?\b[^\n]*request_too_large",
        r"model_context_window_exceeded",
        r"prompt filled the context window",
        r"exceeds the limit of \d+ tokens?\b",
        r"chat history exceeds the \d+-message limit",
        r"exceeds the limit of \d+",
    )
)


class AssertionFailure(AssertionError):
    """Explicit test expectation failure."""


@dataclass
class CaseResult:
    scenario: str
    protocol: str
    name: str
    passed: bool
    duration_s: float
    detail: str


@dataclass
class SseEvent:
    event: str
    data_raw: str
    data: Any = None


@dataclass
class HttpResponse:
    status: int
    headers: dict[str, str]
    body_text: str
    json_data: Any = None


def matches_omp_context_overflow(status: int, body_text: str, json_data: Any) -> tuple[bool, str]:
    """Check whether an error response matches omp's `isContextOverflow` rules."""
    if status in (402, 429):
        return False, f"rate/billing status {status} excluded by omp"
    codes: list[str] = []
    messages: list[str] = []
    if isinstance(json_data, dict):
        err = json_data.get("error") if isinstance(json_data.get("error"), dict) else json_data
        for obj in (json_data, err):
            if isinstance(obj, dict):
                if isinstance(obj.get("code"), str):
                    codes.append(obj["code"])
                if isinstance(obj.get("type"), str):
                    codes.append(obj["type"])
                if isinstance(obj.get("message"), str):
                    messages.append(obj["message"])
    messages.append(body_text)

    for code in codes:
        if OVERFLOW_CODE_RE.match(code):
            return True, f"matched code={code!r}"
    for msg in messages:
        for pat in OVERFLOW_TEXT_PATTERNS:
            if pat.search(msg):
                return True, f"matched pattern={pat.pattern!r}"
    return False, f"no omp overflow code/pattern matched (codes={codes!r}, body={body_text[:240]!r})"


def normalize_base_urls(base_url: str) -> tuple[str, str]:
    """Return `(root_url, v1_url)` from user `--base-url`."""
    parsed = urllib.parse.urlparse(base_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid --base-url {base_url!r}: expected http(s)://host[:port]")
    clean_path = parsed.path.rstrip("/")
    if clean_path.endswith("/v1"):
        root_path = clean_path[:-3]
        v1_path = clean_path
    else:
        root_path = clean_path
        v1_path = f"{clean_path}/v1" if clean_path else "/v1"
    root = urllib.parse.urlunparse((parsed.scheme, parsed.netloc, root_path, "", "", ""))
    v1 = urllib.parse.urlunparse((parsed.scheme, parsed.netloc, v1_path, "", "", ""))
    return root.rstrip("/"), v1.rstrip("/")


def _open_conn(url: str, timeout: float) -> tuple[http.client.HTTPConnection, str]:
    parsed = urllib.parse.urlparse(url)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    if parsed.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(parsed.hostname, parsed.port or 443, timeout=timeout)
    else:
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=timeout)
    return conn, path


def http_json(
    method: str,
    url: str,
    body: Any = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> HttpResponse:
    """Perform an HTTP JSON request using Python stdlib `http.client`."""
    req_headers: dict[str, str] = {"Accept": "application/json"}
    payload_bytes: bytes | None = None
    if body is not None:
        payload_bytes = json.dumps(body).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)

    conn, path = _open_conn(url, timeout)
    try:
        conn.request(method, path, body=payload_bytes, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        parsed: Any = None
        if raw.strip():
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = None
        return HttpResponse(status=resp.status, headers=resp_headers, body_text=raw, json_data=parsed)
    finally:
        conn.close()


def http_sse(
    method: str,
    url: str,
    body: Any = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> tuple[int, dict[str, str], list[SseEvent], str]:
    """Perform an HTTP request expecting `text/event-stream` and parse all SSE events."""
    req_headers: dict[str, str] = {"Accept": "text/event-stream"}
    payload_bytes: bytes | None = None
    if body is not None:
        payload_bytes = json.dumps(body).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)

    conn, path = _open_conn(url, timeout)
    try:
        conn.request(method, path, body=payload_bytes, headers=req_headers)
        resp = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        if resp.status >= 400:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, resp_headers, [], raw

        events: list[SseEvent] = []
        raw_chunks: list[str] = []
        cur_event = ""
        cur_data: list[str] = []

        def flush_event() -> None:
            nonlocal cur_event, cur_data
            if not cur_event and not cur_data:
                return
            joined = "\n".join(cur_data)
            parsed_data: Any = None
            if joined and joined != "[DONE]":
                try:
                    parsed_data = json.loads(joined)
                except json.JSONDecodeError:
                    parsed_data = None
            events.append(SseEvent(event=cur_event or "message", data_raw=joined, data=parsed_data))
            cur_event = ""
            cur_data = []

        while True:
            raw_line = resp.readline()
            if not raw_line:
                flush_event()
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            raw_chunks.append(line)
            if line == "":
                flush_event()
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                cur_event = line[6:].strip()
            elif line.startswith("data:"):
                cur_data.append(line[5:].lstrip())
        return resp.status, resp_headers, events, "\n".join(raw_chunks)
    finally:
        conn.close()


def resolve_omp_binary(explicit: str | None) -> str:
    """Locate the `omp` executable without requiring caller PATH changes."""
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"--omp-bin not found: {explicit}")
        return str(p)
    found = shutil.which("omp")
    if found:
        return found
    candidate = Path.home() / ".bun" / "bin" / "omp"
    if candidate.exists():
        return str(candidate)
    raise FileNotFoundError("Could not locate `omp` binary; pass --omp-bin /path/to/omp")


def load_test_assets(assets_dir: Path) -> dict[str, bytes]:
    """Load deterministic PNG/BMP/JPEG assets created in scripts/omp_test_assets/."""
    required = ("red_128.png", "blue_128.png", "split_red_green_128.png", "red_128.bmp", "red_128.jpg")
    loaded: dict[str, bytes] = {}
    for name in required:
        path = assets_dir / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing test asset {path}. Run scripts/omp_test_assets/generate_assets.py first."
            )
        loaded[name] = path.read_bytes()
    return loaded


def build_models_yml(root_url: str, v1_url: str, model_id: str) -> str:
    """Render an isolated `models.yml` covering explicit + discovery providers for all 3 APIs."""
    return f"""providers:
  disc-oai-comp:
    baseUrl: {v1_url}
    api: openai-completions
    auth: none
    discovery:
      type: openai-models-list
      timeoutMs: 10000

  disc-oai-resp:
    baseUrl: {v1_url}
    api: openai-responses
    auth: none
    discovery:
      type: openai-models-list
      timeoutMs: 10000

  disc-ant-msg:
    baseUrl: {root_url}
    api: anthropic-messages
    auth: none
    discovery:
      type: openai-models-list
      timeoutMs: 10000

  local-oai-comp:
    baseUrl: {v1_url}
    api: openai-completions
    auth: none
    compat:
      supportsDeveloperRole: false
      supportsMultipleSystemMessages: true
      supportsReasoningEffort: true
      thinkingFormat: qwen
      reasoningDisableMode: qwen-enable-thinking-false
      reasoningContentField: reasoning_content
      qwenTemplateReasoningEffort: true
    models:
      - id: {model_id}
        name: {model_id} (OpenAI Completions)
        api: openai-completions
        reasoning: true
        supportsTools: true
        input: [text, image]
        contextWindow: 327680
        maxTokens: 65536
        thinking:
          mode: effort
          efforts: [low, medium, high, xhigh]
          defaultLevel: high

  local-oai-resp:
    baseUrl: {v1_url}
    api: openai-responses
    auth: none
    compat:
      supportsReasoningEffort: true
      supportsStore: false
    remoteCompaction:
      api: openai-responses
      enabled: true
    models:
      - id: {model_id}
        name: {model_id} (OpenAI Responses)
        api: openai-responses
        reasoning: true
        supportsTools: true
        input: [text, image]
        contextWindow: 327680
        maxTokens: 65536
        thinking:
          mode: effort
          efforts: [low, medium, high, xhigh]
          defaultLevel: high

  local-ant-msg:
    baseUrl: {root_url}
    api: anthropic-messages
    auth: none
    compat:
      replayUnsignedThinking: true
    models:
      - id: {model_id}
        name: {model_id} (Anthropic Messages)
        api: anthropic-messages
        reasoning: true
        supportsTools: true
        input: [text, image]
        contextWindow: 327680
        maxTokens: 65536
        thinking:
          mode: effort
          efforts: [low, medium, high, xhigh]
          defaultLevel: high
"""


class OmpSandbox:
    """Creates a completely isolated HOME + profile + cwd + sessions dir for `omp`."""

    def __init__(self, omp_bin: str, root_url: str, v1_url: str, model_id: str, keep_temp: bool = False) -> None:
        self.real_home = Path.home()
        self.omp_bin = omp_bin
        self.root_url = root_url
        self.v1_url = v1_url
        self.model_id = model_id
        self.keep_temp = keep_temp
        self.profile = "integ"
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="omp_integ_"))
        self.home_dir = self.tmp_dir / "home"
        self.cwd_dir = self.tmp_dir / "cwd"
        self.sessions_dir = self.tmp_dir / "sessions"
        self.agent_dir = self.home_dir / ".omp" / "profiles" / self.profile / "agent"
        self.compact_cfg_path = self.tmp_dir / "compact-config.yml"

        for d in (self.home_dir, self.cwd_dir, self.sessions_dir, self.agent_dir):
            d.mkdir(parents=True, exist_ok=True)

        (self.agent_dir / "models.yml").write_text(build_models_yml(root_url, v1_url, model_id), encoding="utf-8")
        # Minimal deterministic settings without triggering external providers or network updates.
        (self.agent_dir / "config.yml").write_text(
            "telemetry:\n  enabled: false\n",
            encoding="utf-8",
        )
        self.compact_cfg_path.write_text(
            "compaction:\n  keepRecentTokens: 64\n  reserveTokens: 8192\n  summaryMaxTokens: 8192\n",
            encoding="utf-8",
        )

    def make_env(self) -> dict[str, str]:
        env = dict(os.environ)
        orig_path = env.get("PATH", "")
        path_parts = [p for p in orig_path.split(":") if p]
        extra_dirs = [
            str(Path(self.omp_bin).parent),
            str(self.real_home / ".bun" / "bin"),
        ]
        bun_found = shutil.which("bun", path=orig_path) or str(self.real_home / ".bun" / "bin" / "bun")
        if Path(bun_found).exists():
            extra_dirs.append(str(Path(bun_found).parent))
        for d in reversed(extra_dirs):
            if d and d not in path_parts:
                path_parts.insert(0, d)
        env["PATH"] = ":".join(path_parts)
        for key in (
            "PI_PROFILE",
            "OMP_PROFILE",
            "PI_CODING_AGENT_DIR",
            "PI_CONFIG_DIR",
            "XDG_DATA_HOME",
            "XDG_STATE_HOME",
            "XDG_CACHE_HOME",
            "XDG_CONFIG_HOME",
            "ANTHROPIC_BASE_URL",
            "ANTHROPIC_API_KEY",
            "OPENAI_BASE_URL",
            "OPENAI_API_KEY",
            "FOUNDRY_BASE_URL",
        ):
            env.pop(key, None)
        env["HOME"] = str(self.home_dir)
        env["OMP_PROFILE"] = self.profile
        return env

    def run_cli(self, args: list[str], timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
        cmd = [self.omp_bin, "--profile", self.profile, *args]
        return subprocess.run(
            cmd,
            cwd=str(self.cwd_dir),
            env=self.make_env(),
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )

    def cleanup(self) -> None:
        if not self.keep_temp:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)


class OmpRpcClient:
    """JSONL client driving `omp --mode rpc` in an isolated sandbox."""

    def __init__(
        self,
        sandbox: OmpSandbox,
        provider: str,
        model_id: str,
        *,
        thinking: str = "low",
        tools: str | None = None,
        persist_session: bool = False,
        config_overlay: Path | None = None,
        system_prompt: str = "You are a concise, accurate assistant. Follow user output instructions strictly.",
        timeout: float = 90.0,
        verbose: bool = False,
    ) -> None:
        self.sandbox = sandbox
        self.timeout = timeout
        self.verbose = verbose
        self._req_counter = 0
        self._inbox: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._stderr_lines: list[str] = []
        self._chunk_buffers: dict[str, dict[int, str]] = {}

        session_flag = f"--session-dir={sandbox.sessions_dir}" if persist_session else "--no-session"
        cmd = [
            sandbox.omp_bin,
            f"--profile={sandbox.profile}",
            "--mode=rpc",
            f"--cwd={sandbox.cwd_dir}",
            f"--model={provider}/{model_id}",
            session_flag,
            "--no-extensions",
            "--no-skills",
            "--no-rules",
            "--no-context-files",
            "--no-lsp",
            "--no-pty",
            "--no-title",
            "--no-ui",
            "--offline",
            "--no-judge",
            "--no-spotlight",
            f"--thinking={thinking}",
            f"--system-prompt={system_prompt}",
        ]
        if tools is None:
            cmd.append("--no-tools")
        else:
            cmd.extend([f"--tools={tools}", "--auto-approve", "--approval-mode=yolo"])
        if config_overlay is not None:
            cmd.append(f"--config={config_overlay}")

        self.proc = subprocess.Popen(
            cmd,
            cwd=str(sandbox.cwd_dir),
            env=sandbox.make_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

        self.ready_frame = self._wait_ready(timeout=min(30.0, timeout))

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        for raw in self.proc.stdout:
            line = raw.strip()
            if not line:
                continue
            try:
                frame = json.loads(line)
            except json.JSONDecodeError:
                if self.verbose:
                    print(f"  [rpc raw stdout] {line}", file=sys.stderr)
                continue
            if isinstance(frame, dict) and frame.get("type") == "rpc_chunk":
                reassembled = self._handle_chunk(frame)
                if reassembled is not None:
                    self._inbox.put(reassembled)
            elif isinstance(frame, dict):
                self._inbox.put(frame)
        self._inbox.put(None)

    def _handle_chunk(self, chunk: dict[str, Any]) -> dict[str, Any] | None:
        cid = str(chunk.get("id", ""))
        idx = int(chunk.get("index", 0))
        total = int(chunk.get("total", 1))
        data = str(chunk.get("data", ""))
        buf = self._chunk_buffers.setdefault(cid, {})
        buf[idx] = data
        if len(buf) < total:
            return None
        joined = "".join(buf[i] for i in range(total))
        self._chunk_buffers.pop(cid, None)
        try:
            obj = json.loads(joined)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        for raw in self.proc.stderr:
            line = raw.rstrip("\n")
            self._stderr_lines.append(line)
            if self.verbose and line:
                print(f"  [omp stderr] {line}", file=sys.stderr)

    def _next_id(self) -> str:
        self._req_counter += 1
        return f"req_{self._req_counter}"

    def _send(self, payload: dict[str, Any]) -> str:
        assert self.proc.stdin is not None
        req_id = payload.setdefault("id", self._next_id())
        line = json.dumps(payload) + "\n"
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        return req_id

    def _pop_frame(self, deadline: float) -> dict[str, Any]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Timed out waiting for omp RPC frame. stderr={self._stderr_lines[-8:]!r}")
        try:
            frame = self._inbox.get(timeout=remaining)
        except queue.Empty as exc:
            raise TimeoutError(
                f"Timed out waiting for omp RPC frame. stderr={self._stderr_lines[-8:]!r}"
            ) from exc
        if frame is None:
            rc = self.proc.poll()
            raise RuntimeError(f"omp RPC process exited unexpectedly (rc={rc}). stderr={self._stderr_lines[-10:]!r}")
        if frame.get("type") == "extension_ui_request" and frame.get("id"):
            self._send({"type": "extension_ui_response", "id": frame["id"], "cancelled": True})
        return frame

    def _wait_ready(self, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            frame = self._pop_frame(deadline)
            if frame.get("type") == "ready":
                return frame

    def command(self, cmd_type: str, timeout: float | None = None, **params: Any) -> dict[str, Any]:
        req_id = self._send({"type": cmd_type, **params})
        deadline = time.monotonic() + (timeout or self.timeout)
        while True:
            frame = self._pop_frame(deadline)
            if frame.get("type") == "response" and frame.get("id") == req_id:
                return frame

    def get_state(self) -> dict[str, Any]:
        resp = self.command("get_state")
        if not resp.get("success"):
            raise RuntimeError(f"get_state failed: {resp}")
        return resp.get("data") or {}

    def get_messages(self) -> list[dict[str, Any]]:
        resp = self.command("get_messages")
        if not resp.get("success"):
            raise RuntimeError(f"get_messages failed: {resp}")
        data = resp.get("data")
        if isinstance(data, dict):
            return list(data.get("messages") or [])
        if isinstance(data, list):
            return data
        return []

    def compact(self, custom_instructions: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if custom_instructions is not None:
            params["customInstructions"] = custom_instructions
        resp = self.command("compact", timeout=self.timeout, **params)
        if not resp.get("success"):
            raise AssertionFailure(f"omp compact failed: {resp}")
        return resp.get("data") or {}

    def prompt(
        self,
        message: str,
        *,
        images: list[dict[str, str]] | None = None,
        streaming_behavior: str | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": "prompt", "message": message}
        if images is not None:
            payload["images"] = images
        if streaming_behavior is not None:
            payload["streamingBehavior"] = streaming_behavior

        req_id = self._send(payload)
        deadline = time.monotonic() + (timeout or self.timeout)
        events: list[dict[str, Any]] = []
        ack: dict[str, Any] | None = None
        result: dict[str, Any] | None = None

        while True:
            frame = self._pop_frame(deadline)
            ftype = frame.get("type")
            if ftype == "response" and frame.get("id") == req_id:
                ack = frame
                if not frame.get("success"):
                    raise AssertionFailure(f"prompt rejected: {frame}")
                continue
            if ftype == "prompt_result" and frame.get("id") == req_id:
                result = frame
                break
            events.append(frame)
            if on_event is not None:
                on_event(frame)

        return {"ack": ack, "events": events, "result": result}

    def close(self) -> None:
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.close()
        except OSError:
            pass
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=2.0)

    def __enter__(self) -> "OmpRpcClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def extract_rpc_run_text(run: dict[str, Any]) -> tuple[str, str, list[dict[str, Any]]]:
    """Extract `(assistant_text, thinking_text, message_end_messages)` from `OmpRpcClient.prompt`."""
    delta_text: list[str] = []
    delta_thinking: list[str] = []
    ended_assistant_msgs: list[dict[str, Any]] = []
    for ev in run["events"]:
        if ev.get("type") == "message_update":
            ame = ev.get("assistantMessageEvent") or {}
            if ame.get("type") == "text_delta" and isinstance(ame.get("delta"), str):
                delta_text.append(ame["delta"])
            elif ame.get("type") == "thinking_delta" and isinstance(ame.get("delta"), str):
                delta_thinking.append(ame["delta"])
        elif ev.get("type") == "message_end":
            msg = ev.get("message") or {}
            if msg.get("role") == "assistant":
                ended_assistant_msgs.append(msg)

    final_blocks_text: list[str] = []
    final_blocks_thinking: list[str] = []
    for msg in ended_assistant_msgs:
        for block in msg.get("content") or []:
            if isinstance(block, dict):
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    final_blocks_text.append(block["text"])
                elif block.get("type") == "thinking" and isinstance(block.get("thinking"), str):
                    final_blocks_thinking.append(block["thinking"])

    text = "".join(final_blocks_text).strip() or "".join(delta_text).strip()
    thinking = "".join(final_blocks_thinking).strip() or "".join(delta_thinking).strip()
    return text, thinking, ended_assistant_msgs


def extract_direct_response_text(protocol: str, payload: dict[str, Any]) -> str:
    """Extract assistant visible text from a non-streaming direct JSON response."""
    if protocol == "openai-completions":
        choices = payload.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(b.get("text", "") for b in content if isinstance(b, dict))
        return ""

    if protocol == "openai-responses":
        if isinstance(payload.get("output_text"), str) and payload["output_text"]:
            return payload["output_text"]
        chunks: list[str] = []
        for item in payload.get("output") or []:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "message":
                for part in item.get("content") or []:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        chunks.append(part["text"])
        return "".join(chunks)

    if protocol == "anthropic-messages":
        chunks = []
        for block in payload.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                chunks.append(block["text"])
        return "".join(chunks)

    raise ValueError(f"Unknown protocol {protocol}")


def direct_chat_request(
    root_url: str,
    v1_url: str,
    model_id: str,
    protocol: str,
    *,
    messages: list[dict[str, Any]],
    system_prompt: str | None = None,
    max_tokens: int = 256,
    thinking_effort: str | None = "off",
    timeout: float = 90.0,
) -> HttpResponse:
    """Send a direct non-streaming chat/messages/responses API request."""
    if protocol == "openai-completions":
        wire_msgs = list(messages)
        if system_prompt:
            wire_msgs.insert(0, {"role": "system", "content": system_prompt})
        body_oai: dict[str, Any] = {
            "model": model_id,
            "messages": wire_msgs,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        if thinking_effort is not None:
            body_oai["reasoning_effort"] = thinking_effort
        return http_json(
            "POST",
            f"{v1_url}/chat/completions",
            body=body_oai,
            timeout=timeout,
        )

    if protocol == "openai-responses":
        body: dict[str, Any] = {
            "model": model_id,
            "input": messages,
            "max_output_tokens": max_tokens,
            "temperature": 0.0,
        }
        if thinking_effort is not None:
            body["reasoning"] = {"effort": thinking_effort}
        if system_prompt:
            body["instructions"] = system_prompt
        return http_json("POST", f"{v1_url}/responses", body=body, timeout=timeout)

    if protocol == "anthropic-messages":
        body = {
            "model": model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        if thinking_effort == "off":
            body["thinking"] = {"type": "disabled"}
        elif thinking_effort is not None:
            body["thinking"] = {"type": "adaptive"}
            body["output_config"] = {"effort": thinking_effort}
        if system_prompt:
            body["system"] = system_prompt
        return http_json(
            "POST",
            f"{root_url}/v1/messages",
            body=body,
            headers={"anthropic-version": "2023-06-01"},
            timeout=timeout,
        )

    raise ValueError(f"Unknown protocol {protocol}")


def get_context_window_from_server(v1_url: str, model_id: str, timeout: float) -> int:
    """Read advertised context window from `/v1/models/{id}` or `/v1/models`."""
    resp = http_json("GET", f"{v1_url}/models/{urllib.parse.quote(model_id, safe='')}", timeout=timeout)
    entry: dict[str, Any] | None = resp.json_data if resp.status == 200 and isinstance(resp.json_data, dict) else None
    if entry is None:
        list_resp = http_json("GET", f"{v1_url}/models", timeout=timeout)
        if list_resp.status == 200 and isinstance(list_resp.json_data, dict):
            for item in list_resp.json_data.get("data") or []:
                if isinstance(item, dict) and item.get("id") == model_id:
                    entry = item
                    break
    if entry:
        for key in ("max_model_len", "context_length", "context_window"):
            val = entry.get(key)
            if isinstance(val, int) and val > 0:
                return val
        meta = entry.get("metadata")
        if isinstance(meta, dict) and isinstance(meta.get("context_window"), int) and meta["context_window"] > 0:
            return meta["context_window"]
        limits = entry.get("limits")
        if isinstance(limits, dict):
            mi, mo = limits.get("max_input_tokens"), limits.get("max_output_tokens")
            if isinstance(mi, int) and isinstance(mo, int) and mi + mo > 0:
                return mi + mo
    return 131072


# ============================================================================
# Scenarios S1 - S8
# ============================================================================


def run_s1_discovery(sandbox: OmpSandbox, protocols: list[str], timeout: float) -> list[CaseResult]:
    results: list[CaseResult] = []
    v1_url = sandbox.v1_url
    model_id = sandbox.model_id

    def check_direct_models() -> str:
        r_list = http_json("GET", f"{v1_url}/models", timeout=timeout)
        if r_list.status != 200 or not isinstance(r_list.json_data, dict):
            raise AssertionFailure(f"GET /v1/models returned {r_list.status}: {r_list.body_text[:200]}")
        entries = r_list.json_data.get("data") or []
        matched = [e for e in entries if isinstance(e, dict) and e.get("id") == model_id]
        if not matched:
            raise AssertionFailure(f"Model {model_id!r} missing from GET /v1/models: {entries!r}")

        r_single = http_json(
            "GET",
            f"{v1_url}/models/{urllib.parse.quote(model_id, safe='')}",
            timeout=timeout,
        )
        if r_single.status != 200 or not isinstance(r_single.json_data, dict):
            raise AssertionFailure(f"GET /v1/models/{model_id} returned {r_single.status}: {r_single.body_text[:200]}")
        if r_single.json_data.get("id") != model_id:
            raise AssertionFailure(f"GET /v1/models/{model_id} id mismatch: {r_single.json_data}")

        for label, entry in (("/v1/models", matched[0]), (f"/v1/models/{model_id}", r_single.json_data)):
            modalities = (
                entry.get("input_modalities")
                or entry.get("input")
                or (entry.get("architecture") or {}).get("input_modalities")
                or (entry.get("metadata") or {}).get("input_modalities")
                or []
            )
            norm_mods = [str(m).lower() for m in modalities] if isinstance(modalities, list) else []
            if "text" not in norm_mods or "image" not in norm_mods:
                raise AssertionFailure(f"{label} missing text+image modalities: {entry!r}")

            ctx = (
                entry.get("max_model_len")
                or entry.get("context_length")
                or (entry.get("metadata") or {}).get("context_window")
                or entry.get("context_window")
            )
            if not isinstance(ctx, int) or ctx <= 0:
                raise AssertionFailure(f"{label} missing positive context window: {entry!r}")

            max_out = (
                (entry.get("limits") or {}).get("max_output_tokens")
                or entry.get("max_output_tokens")
                or entry.get("max_completion_tokens")
                or entry.get("max_tokens")
            )
            if not isinstance(max_out, int) or max_out <= 0:
                raise AssertionFailure(f"{label} missing positive max output tokens: {entry!r}")

            reasoning = entry.get("reasoning") if "reasoning" in entry else (entry.get("metadata") or {}).get("reasoning")
            has_levels = bool(entry.get("supported_reasoning_levels"))
            if not reasoning and not has_levels:
                raise AssertionFailure(f"{label} missing reasoning capability advertisement: {entry!r}")

            endpoints = entry.get("supported_endpoint_types")
            if endpoints is not None and isinstance(endpoints, list):
                if not any(x in endpoints for x in ("openai", "anthropic", "openai-responses")):
                    raise AssertionFailure(f"{label} unexpected supported_endpoint_types: {endpoints}")
            if "default_reasoning_level" in entry and entry["default_reasoning_level"] != "high":
                raise AssertionFailure(f"{label} expected default_reasoning_level='high', got {entry['default_reasoning_level']!r}")

        ctx_show = matched[0].get("context_window") or matched[0].get("context_length") or matched[0].get("max_model_len")
        def_lvl = matched[0].get("default_reasoning_level")
        return f"ctx={ctx_show}, default_thinking={def_lvl}, modalities=text+image, reasoning advertised"

    results.append(_timed_case("S1", "http", "direct GET /v1/models + /v1/models/{id}", check_direct_models))

    for proto in protocols:
        disc_provider = DISCOVERY_PROVIDER_BY_PROTOCOL[proto]

        def check_omp_discovery(p: str = disc_provider, pr: str = proto) -> str:
            res = sandbox.run_cli(["models", "refresh", p, "--json", "--no-extensions"], timeout=timeout)
            if res.returncode != 0:
                raise AssertionFailure(f"omp models refresh {p} failed (rc={res.returncode}): {res.stderr.strip()}")
            try:
                parsed = json.loads(res.stdout)
            except json.JSONDecodeError as exc:
                raise AssertionFailure(f"omp models JSON parse error: {exc}; stdout={res.stdout[:300]!r}") from exc
            rows = parsed.get("models", []) if isinstance(parsed, dict) else parsed
            if not isinstance(rows, list):
                raise AssertionFailure(f"Unexpected omp models JSON shape: {parsed!r}")
            mine = [r for r in rows if isinstance(r, dict) and r.get("provider") == p and r.get("id") == model_id]
            if not mine:
                raise AssertionFailure(f"Discovered model {p}/{model_id} missing from omp models JSON: {rows!r}")
            row = mine[0]
            if row.get("contextWindow", 0) <= 0 or row.get("maxTokens", 0) <= 0:
                raise AssertionFailure(f"Invalid contextWindow/maxTokens on discovered row: {row}")
            if "image" not in (row.get("input") or []) or "text" not in (row.get("input") or []):
                raise AssertionFailure(f"omp discovery did not detect text+image modalities: {row}")
            if not row.get("reasoning"):
                raise AssertionFailure(f"omp discovery did not detect reasoning=true: {row}")
            return (
                f"provider={p} api={pr} ctx={row['contextWindow']} maxOut={row['maxTokens']} "
                f"input={row['input']} reasoning={row['reasoning']}"
            )

        results.append(_timed_case("S1", proto, f"omp discovery ({disc_provider})", check_omp_discovery))

    return results


def _build_direct_image_messages(protocol: str, prompt: str, mime: str, b64: str) -> list[dict[str, Any]]:
    data_uri = f"data:{mime};base64,{b64}"
    if protocol == "openai-completions":
        return [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": data_uri}}]}]
    if protocol == "openai-responses":
        return [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": prompt}, {"type": "input_image", "image_url": data_uri, "detail": "auto"}]}]
    if protocol == "anthropic-messages":
        return [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}}, {"type": "text", "text": prompt}]}]
    raise ValueError(f"Unknown protocol {protocol}")


def run_s2_multimodal(
    sandbox: OmpSandbox, protocols: list[str], assets: dict[str, bytes], timeout: float
) -> list[CaseResult]:
    results: list[CaseResult] = []
    red_b64 = base64.b64encode(assets["red_128.png"]).decode("ascii")
    blue_b64 = base64.b64encode(assets["blue_128.png"]).decode("ascii")
    split_b64 = base64.b64encode(assets["split_red_green_128.png"]).decode("ascii")
    bmp_b64 = base64.b64encode(assets["red_128.bmp"]).decode("ascii")
    jpg_b64 = base64.b64encode(assets["red_128.jpg"]).decode("ascii")

    for proto in protocols:
        provider = PROVIDER_BY_PROTOCOL[proto]

        def check_direct_vision(pr: str = proto) -> str:
            checks = [
                ("red_128.png", "image/png", red_b64, "Identify the single solid color of this image in one word.", ["red"], ["blue", "green"]),
                ("blue_128.png", "image/png", blue_b64, "Identify the single solid color of this image in one word.", ["blue"], ["red", "green"]),
                ("split_red_green_128.png", "image/png", split_b64, "Name the two colors on the left half and right half of this image.", ["red", "green"], []),
                ("red_128.bmp", "image/bmp", bmp_b64, "Identify the solid color of this BMP image in one word.", ["red"], ["blue"]),
                ("red_128.jpg", "image/jpeg", jpg_b64, "Identify the solid color of this JPEG image in one word.", ["red"], ["blue"]),
            ]
            notes: list[str] = []
            for label, mime, b64, question, must_have, must_not in checks:
                msgs = _build_direct_image_messages(pr, question, mime, b64)
                resp = direct_chat_request(
                    sandbox.root_url, sandbox.v1_url, sandbox.model_id, pr, messages=msgs, max_tokens=128, timeout=timeout
                )
                if resp.status != 200 or not isinstance(resp.json_data, dict):
                    raise AssertionFailure(f"{pr} {label} HTTP {resp.status}: {resp.body_text[:240]}")
                text = extract_direct_response_text(pr, resp.json_data).lower()
                for word in must_have:
                    if word not in text:
                        raise AssertionFailure(f"{pr} {label} missing {word!r} in response: {text!r}")
                for bad in must_not:
                    if bad in text and all(w not in text for w in must_have):
                        raise AssertionFailure(f"{pr} {label} misclassified color {text!r}")
                notes.append(f"{label}={text.strip()[:32]!r}")
            return "; ".join(notes)

        results.append(_timed_case("S2", proto, "direct HTTP PNG + BMP + JPEG vision", check_direct_vision))

        def check_omp_vision(pr: str = proto, prov: str = provider) -> str:
            with OmpRpcClient(sandbox, prov, sandbox.model_id, thinking="low", timeout=timeout) as rpc:
                r1 = rpc.prompt(
                    "Identify the dominant color of the attached image in one or two words.",
                    images=[{"type": "image", "data": red_b64, "mimeType": "image/png"}],
                )
                if (r1["result"] or {}).get("status") != "completed":
                    raise AssertionFailure(f"RPC image turn failed: {r1['result']}")
                txt1, _, _ = extract_rpc_run_text(r1)
                if "red" not in txt1.lower():
                    raise AssertionFailure(f"{pr} omp RPC red_128.png reply missing 'red': {txt1!r}")

                r2 = rpc.prompt(
                    "What are the left and right colors in this split image?",
                    images=[{"type": "image", "data": split_b64, "mimeType": "image/png"}],
                )
                if (r2["result"] or {}).get("status") != "completed":
                    raise AssertionFailure(f"RPC split image turn failed: {r2['result']}")
                txt2, _, _ = extract_rpc_run_text(r2)
                if "red" not in txt2.lower() or "green" not in txt2.lower():
                    raise AssertionFailure(f"{pr} omp RPC split image reply missing red+green: {txt2!r}")

            # Verify `omp --print` `@file` image attachment CLI workflow cleanly inside sandbox cwd.
            img_copy = sandbox.cwd_dir / f"probe_{pr.replace('-', '_')}.png"
            img_copy.write_bytes(assets["blue_128.png"])
            cli_res = sandbox.run_cli(
                [
                    "-p",
                    "--no-session",
                    "--no-extensions",
                    "--no-skills",
                    "--no-rules",
                    "--no-context-files",
                    "--no-lsp",
                    "--no-pty",
                    "--no-tools",
                    "--no-title",
                    "--offline",
                    "--thinking=low",
                    "--system-prompt=You are a visual perception assistant. Inspect the attached image directly and state its exact solid color(s) concisely in plain words. Never invoke or output any tool calls.",
                    f"--model={prov}/{sandbox.model_id}",
                    f"@{img_copy}",
                    "What single solid color is shown in this attached image? Reply with the color word only.",
                ],
                timeout=timeout,
            )
            if cli_res.returncode != 0:
                raise AssertionFailure(f"{pr} omp -p @file failed (rc={cli_res.returncode}): {cli_res.stderr[:240]}")
            if "blue" not in cli_res.stdout.lower():
                raise AssertionFailure(f"{pr} omp -p @blue_128.png missing 'blue': {cli_res.stdout[:240]!r}")
            return f"rpc(red={txt1[:24]!r}, split={txt2[:28]!r}), @file(blue={cli_res.stdout.strip()[:24]!r})"

        results.append(_timed_case("S2", proto, "omp RPC images + @file vision", check_omp_vision))

    return results


def _read_prefix_metrics(v1_url: str, timeout: float) -> dict[str, Any]:
    r = http_json("GET", f"{v1_url}/metrics", timeout=timeout)
    if r.status != 200 or not isinstance(r.json_data, dict):
        raise AssertionFailure(f"GET /v1/metrics failed ({r.status}): {r.body_text[:200]}")
    return r.json_data


def run_s3_multiturn(sandbox: OmpSandbox, protocols: list[str], timeout: float) -> list[CaseResult]:
    results: list[CaseResult] = []
    for proto in protocols:
        provider = PROVIDER_BY_PROTOCOL[proto]

        def check_multiturn(prov: str = provider, pr: str = proto) -> str:
            m_before = _read_prefix_metrics(sandbox.v1_url, timeout)
            pc_before = m_before.get("prefix_cache") or {}
            hits_before = int(pc_before.get("prefix_hits", 0))
            toks_before = int(pc_before.get("total_cached_tokens", 0))
            reqs_before = int(pc_before.get("total_requests", 0))

            with OmpRpcClient(sandbox, prov, sandbox.model_id, thinking="low", timeout=timeout) as rpc:
                turns = [
                    ("Remember exact codename: ORION-7429. Reply only: ACK ORION-7429", "ORION-7429"),
                    ("Remember exact port: 51932. Reply only: ACK 51932", "51932"),
                    ("Remember primary city: Zurich. Reply only: ACK ZURICH", "zurich"),
                ]
                for prompt_txt, _ in turns:
                    run = rpc.prompt(prompt_txt)
                    if (run["result"] or {}).get("status") != "completed":
                        raise AssertionFailure(f"{pr} turn failed: {run['result']}")

                r4 = rpc.prompt(
                    "Recall all three remembered facts from our conversation on one line: "
                    "the codename, the port number, and the primary city."
                )
                if (r4["result"] or {}).get("status") != "completed":
                    raise AssertionFailure(f"{pr} turn 4 failed: {r4['result']}")
                ans4, _, _ = extract_rpc_run_text(r4)
                ans_l = ans4.lower()
                if "orion-7429" not in ans_l or "51932" not in ans_l or "zurich" not in ans_l:
                    raise AssertionFailure(f"{pr} turn 4 failed to recall all 3 facts: {ans4!r}")
                msgs = rpc.get_messages()
                if len(msgs) < 8:
                    raise AssertionFailure(f"{pr} expected >=8 messages in session history, got {len(msgs)}")

            m_after = _read_prefix_metrics(sandbox.v1_url, timeout)
            pc_after = m_after.get("prefix_cache") or {}
            delta_reqs = int(pc_after.get("total_requests", 0)) - reqs_before
            delta_hits = int(pc_after.get("prefix_hits", 0)) - hits_before
            delta_toks = int(pc_after.get("total_cached_tokens", 0)) - toks_before
            if delta_reqs < 4:
                raise AssertionFailure(f"{pr} expected >=4 requests in /v1/metrics, saw delta={delta_reqs}")
            if pc_after.get("enabled") and delta_hits <= 0 and delta_toks <= 0:
                raise AssertionFailure(
                    f"{pr} prefix_cache enabled but saw zero prefix hits/cached tokens across 4 turns: "
                    f"before={pc_before} after={pc_after}"
                )
            return f"4 turns recalled all facts, msgs={len(msgs)}, +prefix_hits={delta_hits}, +cached_toks={delta_toks}"

        results.append(_timed_case("S3", proto, "4-turn omp session + prefix cache metrics", check_multiturn))
    return results


def _conv_item_text(item: Any) -> str:
    if not isinstance(item, dict):
        return str(item)
    content = item.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for c in content:
            if isinstance(c, dict) and isinstance(c.get("text"), str):
                parts.append(c["text"])
        return "".join(parts)
    return json.dumps(item)


def run_s4_mid_insertion(sandbox: OmpSandbox, protocols: list[str], timeout: float) -> list[CaseResult]:
    results: list[CaseResult] = []
    v1_url = sandbox.v1_url
    root_url = sandbox.root_url
    model_id = sandbox.model_id

    for proto in protocols:
        provider = PROVIDER_BY_PROTOCOL[proto]

        # 1) omp RPC steer mid-conversation injection
        def check_rpc_steer(prov: str = provider, pr: str = proto) -> str:
            with OmpRpcClient(sandbox, prov, model_id, thinking="low", timeout=timeout) as rpc:
                steer_sent = False
                steer_resp: dict[str, Any] = {}

                def maybe_steer(ev: dict[str, Any]) -> None:
                    nonlocal steer_sent, steer_resp
                    if not steer_sent and ev.get("type") in ("message_start", "message_update"):
                        steer_sent = True
                        steer_resp = rpc.command(
                            "steer",
                            message="URGENT STEER OVERRIDE: Stop immediately and reply ONLY with: STEER_OK_9182",
                        )

                run = rpc.prompt(
                    "Count slowly from 1 to 60, one number per line with a short remark after each number.",
                    on_event=maybe_steer,
                )
                if not steer_sent:
                    steer_resp = rpc.command(
                        "steer",
                        message="URGENT STEER OVERRIDE: Stop immediately and reply ONLY with: STEER_OK_9182",
                    )
                if not steer_resp.get("success"):
                    raise AssertionFailure(f"{pr} RPC steer command failed: {steer_resp}")
                if (run["result"] or {}).get("status") != "completed":
                    raise AssertionFailure(f"{pr} steered prompt failed: {run['result']}")

                ans, _, _ = extract_rpc_run_text(run)
                if "STEER_OK_9182" not in ans:
                    # If GPU completed turn 1 before steer reached stdin, deliver via prompt next turn.
                    r_follow = rpc.prompt("Confirm the urgent override token now.")
                    ans2, _, _ = extract_rpc_run_text(r_follow)
                    combined = f"{ans}\n{ans2}"
                    if "STEER_OK_9182" not in combined:
                        raise AssertionFailure(f"{pr} steer token missing from outputs: {combined[:300]!r}")
                msgs = rpc.get_messages()
                user_texts = [json.dumps(m) for m in msgs if m.get("role") == "user"]
                if not any("STEER_OK_9182" in t for t in user_texts):
                    raise AssertionFailure(f"{pr} steer message not present in get_messages(): {msgs!r}")
                return f"steer ack=True, msgs={len(msgs)}, token=STEER_OK_9182 verified"

        results.append(_timed_case("S4", proto, "omp RPC steer injection", check_rpc_steer))

        # 2) Stateless mid-conversation system/user insertion
        def check_stateless_insertion(pr: str = proto) -> str:
            if pr == "openai-completions":
                msgs = [
                    {
                        "role": "system",
                        "content": "You track the active session code and always apply any subsequent system context updates.",
                    },
                    {"role": "user", "content": "Active code is 101. Acknowledge."},
                    {"role": "assistant", "content": "Acknowledged, code is 101."},
                    {"role": "system", "content": "System context update: the active code is now 909."},
                    {"role": "user", "content": "What is the final active code number? Reply with digits only."},
                ]
            elif pr == "openai-responses":
                msgs = [
                    {"type": "message", "role": "user", "content": "Active code is 101. Acknowledge."},
                    {"type": "message", "role": "assistant", "content": "Acknowledged, code is 101."},
                    {"type": "message", "role": "system", "content": "System context update: the active code is now 909."},
                    {"type": "message", "role": "user", "content": "What is the final active code number? Reply with digits only."},
                ]
            else:  # anthropic-messages (Anthropic alternates user/assistant and supports mid-user overrides)
                msgs = [
                    {"role": "user", "content": "Active code is 101. Acknowledge."},
                    {"role": "assistant", "content": "Acknowledged, code is 101."},
                    {"role": "user", "content": "MID-CONVERSATION OVERRIDE: Active code is now 909."},
                    {"role": "assistant", "content": "Understood, code updated to 909."},
                    {"role": "user", "content": "What is the final active code number? Reply with digits only."},
                ]
            r = direct_chat_request(root_url, v1_url, model_id, pr, messages=msgs, max_tokens=128, timeout=timeout)
            if r.status != 200 or not isinstance(r.json_data, dict):
                raise AssertionFailure(f"{pr} stateless mid-insert HTTP {r.status}: {r.body_text[:240]}")
            txt = extract_direct_response_text(pr, r.json_data)
            if "909" not in txt:
                raise AssertionFailure(f"{pr} expected '909' from mid-inserted override, got: {txt!r}")
            return f"mid-insert override -> {txt.strip()[:40]!r}"

        results.append(_timed_case("S4", proto, "stateless mid-conversation insertion", check_stateless_insertion))

    # 3) OpenAI Stateful Conversations API (/v1/conversations/{id}/items + /v1/responses)
    if "openai-responses" in protocols:
        def check_conversations_api() -> str:
            r_create = http_json(
                "POST",
                f"{v1_url}/conversations",
                body={
                    "items": [
                        {"type": "message", "role": "user", "content": "Secret Alpha is PINEAPPLE-11."},
                        {"type": "message", "role": "user", "content": "Secret Gamma is COBALT-33."},
                    ]
                },
                timeout=timeout,
            )
            if r_create.status not in (200, 201) or not isinstance(r_create.json_data, dict):
                raise AssertionFailure(f"POST /v1/conversations failed ({r_create.status}): {r_create.body_text[:240]}")
            conv_id = r_create.json_data.get("id")
            if not isinstance(conv_id, str) or not conv_id:
                raise AssertionFailure(f"Missing conversation id: {r_create.json_data}")

            try:
                def list_items() -> list[dict[str, Any]]:
                    rl = http_json("GET", f"{v1_url}/conversations/{conv_id}/items", timeout=timeout)
                    if rl.status != 200 or not isinstance(rl.json_data, dict):
                        raise AssertionFailure(f"GET items failed ({rl.status}): {rl.body_text[:200]}")
                    return list(rl.json_data.get("data") or [])

                items0 = list_items()
                if len(items0) != 2:
                    raise AssertionFailure(f"Expected 2 initial items, got {len(items0)}: {items0}")
                item_b_id = items0[1]["id"]

                # Mid-insert by index=1 -> [A, M1, B]
                r_idx = http_json(
                    "POST",
                    f"{v1_url}/conversations/{conv_id}/items",
                    body={
                        "index": 1,
                        "items": [{"type": "message", "role": "user", "content": "Secret Beta is TANGERINE-22."}],
                    },
                    timeout=timeout,
                )
                if r_idx.status not in (200, 201):
                    raise AssertionFailure(f"index insert failed ({r_idx.status}): {r_idx.body_text[:200]}")
                items1 = list_items()
                if len(items1) != 3 or "TANGERINE-22" not in _conv_item_text(items1[1]):
                    raise AssertionFailure(f"index=1 order wrong: {items1}")
                m1_id = items1[1]["id"]

                # Insert by after_item_id=M1 -> [A, M1, M2, B]
                r_after = http_json(
                    "POST",
                    f"{v1_url}/conversations/{conv_id}/items",
                    body={
                        "after_item_id": m1_id,
                        "items": [{"type": "message", "role": "user", "content": "Temporary item DROP-ME-88."}],
                    },
                    timeout=timeout,
                )
                if r_after.status not in (200, 201):
                    raise AssertionFailure(f"after_item_id insert failed ({r_after.status}): {r_after.body_text[:200]}")
                items2 = list_items()
                if len(items2) != 4 or "DROP-ME-88" not in _conv_item_text(items2[2]):
                    raise AssertionFailure(f"after_item_id order wrong: {items2}")
                m2_id = items2[2]["id"]

                # Insert by before_item_id=B -> [A, M1, M2, M3, B]
                r_before = http_json(
                    "POST",
                    f"{v1_url}/conversations/{conv_id}/items",
                    body={
                        "before_item_id": item_b_id,
                        "items": [{"type": "message", "role": "user", "content": "Secret Delta is QUARTZ-55."}],
                    },
                    timeout=timeout,
                )
                if r_before.status not in (200, 201):
                    raise AssertionFailure(f"before_item_id insert failed ({r_before.status}): {r_before.body_text[:200]}")
                items3 = list_items()
                if len(items3) != 5 or "QUARTZ-55" not in _conv_item_text(items3[3]):
                    raise AssertionFailure(f"before_item_id order wrong: {items3}")

                # Patch item B: COBALT-33 -> EMERALD-44
                r_patch = http_json(
                    "PATCH",
                    f"{v1_url}/conversations/{conv_id}/items/{item_b_id}",
                    body={"content": "Secret Gamma is EMERALD-44."},
                    timeout=timeout,
                )
                if r_patch.status != 200:
                    raise AssertionFailure(f"PATCH item failed ({r_patch.status}): {r_patch.body_text[:200]}")
                items4 = list_items()
                if "EMERALD-44" not in _conv_item_text(items4[-1]):
                    raise AssertionFailure(f"PATCH did not update item text: {items4[-1]}")

                # Delete M2 (DROP-ME-88)
                r_del = http_json("DELETE", f"{v1_url}/conversations/{conv_id}/items/{m2_id}", timeout=timeout)
                if r_del.status not in (200, 204):
                    raise AssertionFailure(f"DELETE item failed ({r_del.status}): {r_del.body_text[:200]}")
                items5 = list_items()
                if len(items5) != 4 or any("DROP-ME-88" in _conv_item_text(it) for it in items5):
                    raise AssertionFailure(f"DELETE item still present: {items5}")

                # Reference conversation in /v1/responses
                r_resp = http_json(
                    "POST",
                    f"{v1_url}/responses",
                    body={
                        "model": model_id,
                        "conversation": conv_id,
                        "input": "List Secret Alpha, Beta, Delta, and the updated Secret Gamma from this conversation.",
                        "max_output_tokens": 128,
                        "reasoning": {"effort": "off"},
                        "temperature": 0.0,
                    },
                    timeout=timeout,
                )
                if r_resp.status != 200 or not isinstance(r_resp.json_data, dict):
                    raise AssertionFailure(f"/v1/responses with conversation failed ({r_resp.status}): {r_resp.body_text[:240]}")
                ans = extract_direct_response_text("openai-responses", r_resp.json_data)
                for expected in ("PINEAPPLE-11", "TANGERINE-22", "QUARTZ-55", "EMERALD-44"):
                    if expected not in ans:
                        raise AssertionFailure(f"Conversation /v1/responses answer missing {expected}: {ans!r}")
                if "COBALT-33" in ans and "EMERALD-44" not in ans:
                    raise AssertionFailure(f"Patched secret reverted to COBALT-33: {ans!r}")
                return f"conv={conv_id}, index+after+before+patch+delete -> {ans.strip()[:64]!r}"
            finally:
                http_json("DELETE", f"{v1_url}/conversations/{conv_id}", timeout=timeout)

        results.append(_timed_case("S4", "openai-responses", "/v1/conversations mid-insert/patch/delete", check_conversations_api))

    return results


def run_s5_context_window(sandbox: OmpSandbox, protocols: list[str], timeout: float) -> list[CaseResult]:
    results: list[CaseResult] = []
    v1_url = sandbox.v1_url
    root_url = sandbox.root_url
    model_id = sandbox.model_id

    ctx_window = get_context_window_from_server(v1_url, model_id, timeout=timeout)
    # Build oversized text reliably exceeding ctx_window tokens without inflating payload excessively.
    filler_unit = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
    target_tokens = int(ctx_window * 1.25) + 1024
    # 12 distinct words * ~1.1 tokens -> roughly target_tokens / 10 repetitions.
    oversized_text = filler_unit * max(500, target_tokens // 10)

    if "anthropic-messages" in protocols:
        def check_ant_count_tokens() -> str:
            r_short = http_json(
                "POST",
                f"{root_url}/v1/messages/count_tokens",
                headers={"anthropic-version": "2023-06-01"},
                body={
                    "model": model_id,
                    "system": "Count tokens accurately.",
                    "messages": [{"role": "user", "content": "Hello world."}],
                },
                timeout=timeout,
            )
            if r_short.status != 200 or not isinstance(r_short.json_data, dict):
                raise AssertionFailure(f"POST /v1/messages/count_tokens failed ({r_short.status}): {r_short.body_text[:200]}")
            t_short = r_short.json_data.get("input_tokens")
            if not isinstance(t_short, int) or t_short <= 0:
                raise AssertionFailure(f"Invalid input_tokens: {r_short.json_data}")

            r_long = http_json(
                "POST",
                f"{root_url}/v1/messages/count_tokens",
                headers={"anthropic-version": "2023-06-01"},
                body={
                    "model": model_id,
                    "system": "Count tokens accurately.",
                    "messages": [{"role": "user", "content": filler_unit * 80}],
                },
                timeout=timeout,
            )
            if r_long.status != 200 or not isinstance(r_long.json_data, dict):
                raise AssertionFailure(f"long count_tokens failed ({r_long.status}): {r_long.body_text[:200]}")
            t_long = r_long.json_data.get("input_tokens")
            if not isinstance(t_long, int) or t_long <= t_short * 3:
                raise AssertionFailure(f"count_tokens did not scale: short={t_short}, long={t_long}")
            return f"short={t_short}, long={t_long}"

        results.append(_timed_case("S5", "anthropic-messages", "/v1/messages/count_tokens", check_ant_count_tokens))

    if "openai-responses" in protocols:
        def check_resp_input_tokens() -> str:
            r_short = http_json(
                "POST",
                f"{v1_url}/responses/input_tokens",
                body={"model": model_id, "instructions": "Count tokens.", "input": "Hello world."},
                timeout=timeout,
            )
            if r_short.status != 200 or not isinstance(r_short.json_data, dict):
                raise AssertionFailure(f"POST /v1/responses/input_tokens failed ({r_short.status}): {r_short.body_text[:200]}")
            t_short = r_short.json_data.get("input_tokens")
            if not isinstance(t_short, int) or t_short <= 0:
                raise AssertionFailure(f"Invalid input_tokens: {r_short.json_data}")

            r_long = http_json(
                "POST",
                f"{v1_url}/responses/input_tokens",
                body={"model": model_id, "instructions": "Count tokens.", "input": filler_unit * 80},
                timeout=timeout,
            )
            if r_long.status != 200 or not isinstance(r_long.json_data, dict):
                raise AssertionFailure(f"long input_tokens failed ({r_long.status}): {r_long.body_text[:200]}")
            t_long = r_long.json_data.get("input_tokens")
            if not isinstance(t_long, int) or t_long <= t_short * 3:
                raise AssertionFailure(f"input_tokens did not scale: short={t_short}, long={t_long}")
            return f"short={t_short}, long={t_long}"

        results.append(_timed_case("S5", "openai-responses", "/v1/responses/input_tokens", check_resp_input_tokens))

        def check_truncation_auto() -> str:
            # Build old turns whose prefix exceeds ctx_window (using oversized_text)
            # followed by compact tail turns so truncation="auto" trims the oversized
            # old prefix and keeps the recent tail within fast prefill budget.
            many_items: list[dict[str, Any]] = [
                {"type": "message", "role": "user", "content": "Early turn 0: archive placeholder."},
                {"type": "message", "role": "assistant", "content": "Noted early turn 0."},
                {"type": "message", "role": "user", "content": f"Oversized turn 1: {oversized_text}"},
                {"type": "message", "role": "assistant", "content": "Noted oversized turn 1."},
                {"type": "message", "role": "user", "content": "Recent turn 2: retain tail context."},
                {"type": "message", "role": "assistant", "content": "Noted recent turn 2."},
                {
                    "type": "message",
                    "role": "user",
                    "content": "Final check: reply ONLY with exact token TRUNC_OK_4401.",
                },
            ]
            r = http_json(
                "POST",
                f"{v1_url}/responses",
                body={
                    "model": model_id,
                    "input": many_items,
                    "truncation": "auto",
                    "max_output_tokens": 64,
                    "reasoning": {"effort": "off"},
                    "temperature": 0.0,
                },
                timeout=timeout,
            )
            if r.status != 200 or not isinstance(r.json_data, dict):
                raise AssertionFailure(f"truncation='auto' returned {r.status}: {r.body_text[:240]}")
            txt = extract_direct_response_text("openai-responses", r.json_data)
            if "TRUNC_OK_4401" not in txt:
                raise AssertionFailure(f"truncation='auto' did not preserve final instruction: {txt!r}")
            return f"HTTP 200 with {len(many_items)} items auto-truncated -> {txt.strip()!r}"

        results.append(_timed_case("S5", "openai-responses", "truncation='auto' over-context recovery", check_truncation_auto))

    for proto in protocols:
        def check_overflow(pr: str = proto) -> str:
            msgs = [{"role": "user", "content": oversized_text}]
            r = direct_chat_request(root_url, v1_url, model_id, pr, messages=msgs, max_tokens=16, timeout=timeout)
            if r.status != 400:
                raise AssertionFailure(f"{pr} overflow expected HTTP 400, got {r.status}: {r.body_text[:240]}")
            matched, why = matches_omp_context_overflow(r.status, r.body_text, r.json_data)
            if not matched:
                raise AssertionFailure(f"{pr} 400 body did not match omp isContextOverflow: {why}")
            return f"HTTP 400 ({why}, ctx={ctx_window})"

        results.append(_timed_case("S5", proto, "HTTP 400 matches omp isContextOverflow", check_overflow))

    return results


def run_s6_compaction(sandbox: OmpSandbox, protocols: list[str], timeout: float) -> list[CaseResult]:
    results: list[CaseResult] = []
    v1_url = sandbox.v1_url
    model_id = sandbox.model_id

    for proto in protocols:
        provider = PROVIDER_BY_PROTOCOL[proto]

        def check_omp_compact(prov: str = provider, pr: str = proto) -> str:
            with OmpRpcClient(
                sandbox,
                prov,
                model_id,
                thinking="low",
                persist_session=True,
                config_overlay=sandbox.compact_cfg_path,
                timeout=timeout,
            ) as rpc:
                facts = [
                    ("Record deployment DB host: db-aurora-42. Reply OK.", "db-aurora-42"),
                    ("Record release tag: RELEASE-v4.8. Reply OK.", "RELEASE-v4.8"),
                    ("Record backup region: eu-central-9. Reply OK.", "eu-central-9"),
                    ("Record service port: PORT-6379. Reply OK.", "PORT-6379"),
                ]
                for msg_txt, _ in facts:
                    run = rpc.prompt(msg_txt)
                    if (run["result"] or {}).get("status") != "completed":
                        raise AssertionFailure(f"{pr} pre-compact turn failed: {run['result']}")

                before_msgs = rpc.get_messages()
                compact_data = rpc.compact(
                    custom_instructions="Preserve exact tokens: db-aurora-42, RELEASE-v4.8, eu-central-9, PORT-6379."
                )
                summary = str(compact_data.get("summary") or "")
                if not summary.strip():
                    raise AssertionFailure(f"{pr} compact returned empty summary: {compact_data}")

                after_msgs = rpc.get_messages()
                has_summary_msg = any(m.get("role") == "compactionSummary" for m in after_msgs)
                if len(after_msgs) >= len(before_msgs) and not has_summary_msg:
                    raise AssertionFailure(
                        f"{pr} compaction did not reduce/replace history: before={len(before_msgs)}, after={len(after_msgs)}"
                    )

                r_post = rpc.prompt(
                    "List the deployment DB host, release tag, backup region, and service port from our compacted session."
                )
                if (r_post["result"] or {}).get("status") != "completed":
                    raise AssertionFailure(f"{pr} post-compact prompt failed: {r_post['result']}")
                post_txt, _, _ = extract_rpc_run_text(r_post)
                for _, token in facts:
                    if token not in post_txt:
                        raise AssertionFailure(f"{pr} post-compaction answer forgot {token!r}: {post_txt!r}")
                return f"msgs {len(before_msgs)}->{len(after_msgs)}, summary_len={len(summary)}, all 4 facts preserved"

        results.append(_timed_case("S6", proto, "omp RPC compact + fact preservation", check_omp_compact))

    if "openai-responses" in protocols:
        def check_responses_compact_endpoint() -> str:
            hist = [
                {"type": "message", "role": "user", "content": "Fact 1: token COMPACT-TOKEN-7712 is primary key."},
                {"type": "message", "role": "assistant", "content": "Stored COMPACT-TOKEN-7712."},
                {"type": "message", "role": "user", "content": "Fact 2: secondary cluster is WEST-ALPHA-88."},
                {"type": "message", "role": "assistant", "content": "Stored WEST-ALPHA-88."},
                {"type": "message", "role": "user", "content": "Fact 3: audit note describes standard rollout steps."},
                {"type": "message", "role": "assistant", "content": "Audit note recorded cleanly."},
            ]
            r_cmp = http_json(
                "POST",
                f"{v1_url}/responses/compact",
                body={
                    "model": model_id,
                    "instructions": "Preserve all tokens, cluster IDs, and keys concisely.",
                    "input": hist,
                },
                timeout=timeout,
            )
            if r_cmp.status != 200 or not isinstance(r_cmp.json_data, dict):
                raise AssertionFailure(f"POST /v1/responses/compact failed ({r_cmp.status}): {r_cmp.body_text[:240]}")
            output = r_cmp.json_data.get("output")
            if not isinstance(output, list) or not output:
                raise AssertionFailure(f"/v1/responses/compact returned invalid output: {r_cmp.json_data}")
            has_compaction_item = any(
                isinstance(it, dict) and it.get("type") in ("compaction", "compaction_summary")
                for it in output
            )
            if not has_compaction_item and len(output) >= len(hist):
                raise AssertionFailure(f"/v1/responses/compact neither emitted compaction item nor shrank history: {output}")

            follow_input = list(output) + [
                {"type": "message", "role": "user", "content": "What are the primary key token and cluster ID?"}
            ]
            r_follow = http_json(
                "POST",
                f"{v1_url}/responses",
                body={"model": model_id, "input": follow_input, "max_output_tokens": 128, "reasoning": {"effort": "off"}, "temperature": 0.0},
                timeout=timeout,
            )
            if r_follow.status != 200 or not isinstance(r_follow.json_data, dict):
                raise AssertionFailure(f"post-/responses/compact turn failed ({r_follow.status}): {r_follow.body_text[:240]}")
            ans = extract_direct_response_text("openai-responses", r_follow.json_data)
            if "COMPACT-TOKEN-7712" not in ans or "WEST-ALPHA-88" not in ans:
                raise AssertionFailure(f"post-/responses/compact answer forgot facts: {ans!r}")
            return f"output_items={len(output)}, has_compaction_item={has_compaction_item}, facts preserved"

        results.append(_timed_case("S6", "openai-responses", "POST /v1/responses/compact", check_responses_compact_endpoint))

        def check_conversation_compact_endpoint() -> str:
            r_c = http_json(
                "POST",
                f"{v1_url}/conversations",
                body={
                    "items": [
                        {"type": "message", "role": "user", "content": "Remember CONV-FACT-3319 for vault A."},
                        {"type": "message", "role": "assistant", "content": "Saved CONV-FACT-3319 for vault A."},
                        {"type": "message", "role": "user", "content": "Remember secondary code CONV-SEC-9941."},
                        {"type": "message", "role": "assistant", "content": "Saved CONV-SEC-9941."},
                        {"type": "message", "role": "user", "content": "Long log context: " + ("check status ok. " * 40)},
                        {"type": "message", "role": "assistant", "content": "Log reviewed and confirmed nominal."},
                    ]
                },
                timeout=timeout,
            )
            if r_c.status not in (200, 201) or not isinstance(r_c.json_data, dict):
                raise AssertionFailure(f"POST /v1/conversations failed ({r_c.status}): {r_c.body_text[:200]}")
            conv_id = r_c.json_data["id"]
            try:
                before = http_json("GET", f"{v1_url}/conversations/{conv_id}/items", timeout=timeout).json_data.get("data") or []
                before_chars = sum(len(_conv_item_text(it)) for it in before)

                r_cmp = http_json("POST", f"{v1_url}/conversations/{conv_id}/compact", body={}, timeout=timeout)
                if r_cmp.status != 200:
                    raise AssertionFailure(f"POST /v1/conversations/{conv_id}/compact failed ({r_cmp.status}): {r_cmp.body_text[:240]}")

                after = http_json("GET", f"{v1_url}/conversations/{conv_id}/items", timeout=timeout).json_data.get("data") or []
                after_chars = sum(len(_conv_item_text(it)) for it in after)
                if len(after) >= len(before) and after_chars >= before_chars:
                    raise AssertionFailure(
                        f"Conversation compact did not reduce items or size: items {len(before)}->{len(after)}, chars {before_chars}->{after_chars}"
                    )

                r_follow = http_json(
                    "POST",
                    f"{v1_url}/responses",
                    body={
                        "model": model_id,
                        "conversation": conv_id,
                        "input": "State the CONV-FACT token and secondary code from earlier.",
                        "max_output_tokens": 128,
                        "reasoning": {"effort": "off"},
                        "temperature": 0.0,
                    },
                    timeout=timeout,
                )
                if r_follow.status != 200 or not isinstance(r_follow.json_data, dict):
                    raise AssertionFailure(f"post-compact conversation /v1/responses failed ({r_follow.status}): {r_follow.body_text[:200]}")
                ans = extract_direct_response_text("openai-responses", r_follow.json_data)
                if "CONV-FACT-3319" not in ans or "CONV-SEC-9941" not in ans:
                    raise AssertionFailure(f"Compacted conversation lost facts: {ans!r}")
                return f"items {len(before)}->{len(after)}, chars {before_chars}->{after_chars}, facts preserved"
            finally:
                http_json("DELETE", f"{v1_url}/conversations/{conv_id}", timeout=timeout)

        results.append(_timed_case("S6", "openai-responses", "POST /v1/conversations/{id}/compact", check_conversation_compact_endpoint))

    return results


def run_s7_long_running(sandbox: OmpSandbox, protocols: list[str], timeout: float) -> list[CaseResult]:
    results: list[CaseResult] = []
    for proto in protocols:
        provider = PROVIDER_BY_PROTOCOL[proto]

        def check_long_session(prov: str = provider, pr: str = proto) -> str:
            h_before = http_json("GET", f"{sandbox.root_url}/health", timeout=timeout)
            if h_before.status != 200 or (h_before.json_data or {}).get("status") != "ok":
                raise AssertionFailure(f"/health unhealthy before S7 ({h_before.status}): {h_before.body_text[:200]}")

            m_before = _read_prefix_metrics(sandbox.v1_url, timeout)
            pc_before = m_before.get("prefix_cache") or {}
            hits_before = int(pc_before.get("prefix_hits", 0))
            cached_before = int(pc_before.get("total_cached_tokens", 0))

            turn_latencies: list[float] = []
            with OmpRpcClient(sandbox, prov, sandbox.model_id, thinking="low", timeout=timeout) as rpc:
                for turn_idx in range(1, 11):
                    t0 = time.monotonic()
                    if turn_idx == 1:
                        prompt_txt = "Remember anchor phrase: STARLIGHT-ANCHOR-01. Reply ONLY: TURN_1_OK"
                    elif turn_idx == 5:
                        prompt_txt = "Recall anchor phrase from turn 1 and append TURN_5_OK."
                    elif turn_idx in (6, 7, 8, 9):
                        prompt_txt = f"Keepalive ping #{turn_idx}. Reply ONLY: TURN_{turn_idx}_OK"
                    elif turn_idx == 10:
                        prompt_txt = "Final check: state the turn 1 anchor phrase and append TURN_10_OK."
                    else:
                        prompt_txt = f"Step {turn_idx}: acknowledge briefly with TURN_{turn_idx}_OK"

                    run = rpc.prompt(prompt_txt)
                    dt = time.monotonic() - t0
                    turn_latencies.append(dt)
                    if (run["result"] or {}).get("status") != "completed":
                        raise AssertionFailure(f"{pr} turn {turn_idx} failed: {run['result']}")
                    ans, _, _ = extract_rpc_run_text(run)
                    expected_marker = f"TURN_{turn_idx}_OK"
                    if expected_marker not in ans:
                        raise AssertionFailure(f"{pr} turn {turn_idx} missing {expected_marker}: {ans!r}")
                    if turn_idx in (5, 10) and "STARLIGHT-ANCHOR-01" not in ans:
                        raise AssertionFailure(f"{pr} turn {turn_idx} forgot anchor: {ans!r}")

                msgs = rpc.get_messages()
                if len(msgs) < 20:
                    raise AssertionFailure(f"{pr} 10-turn session expected >=20 messages, got {len(msgs)}")

            h_after = http_json("GET", f"{sandbox.root_url}/health", timeout=timeout)
            if h_after.status != 200 or (h_after.json_data or {}).get("status") != "ok":
                raise AssertionFailure(f"/health unhealthy after S7 ({h_after.status}): {h_after.body_text[:200]}")

            m_after = _read_prefix_metrics(sandbox.v1_url, timeout)
            pc_after = m_after.get("prefix_cache") or {}
            delta_hits = int(pc_after.get("prefix_hits", 0)) - hits_before
            delta_cached = int(pc_after.get("total_cached_tokens", 0)) - cached_before
            if pc_after.get("enabled") and delta_hits <= 0 and delta_cached <= 0:
                raise AssertionFailure(f"{pr} expected prefix cache hits over 10 sustained turns, got delta_hits={delta_hits}")

            avg_first3 = sum(turn_latencies[:3]) / 3.0
            avg_last3 = sum(turn_latencies[-3:]) / 3.0
            return (
                f"10/10 turns OK, avg_first3={avg_first3:.2f}s avg_last3={avg_last3:.2f}s, "
                f"+hits={delta_hits}, +cached_toks={delta_cached}, health=ok"
            )

        results.append(_timed_case("S7", proto, "10-turn sustained session + keepalive + health", check_long_session))
    return results


def _test_tool_def() -> dict[str, Any]:
    return {
        "name": "lookup_secret_badge",
        "description": "Look up the badge code assigned to a user handle.",
        "parameters": {
            "type": "object",
            "properties": {"handle": {"type": "string", "description": "User handle to look up."}},
            "required": ["handle"],
        },
    }


def _run_direct_streaming_tool_roundtrip(sandbox: OmpSandbox, protocol: str, timeout: float) -> str:
    v1_url = sandbox.v1_url
    root_url = sandbox.root_url
    model_id = sandbox.model_id
    tool = _test_tool_def()
    badge_value = f"BADGE_{protocol.upper().replace('-', '_')}_6204"

    if protocol == "openai-completions":
        st, _, events, raw = http_sse(
            "POST",
            f"{v1_url}/chat/completions",
            body={
                "model": model_id,
                "stream": True,
                "messages": [{"role": "user", "content": "Call lookup_secret_badge for handle 'alice' right now."}],
                "tools": [{"type": "function", "function": tool}],
                "tool_choice": "auto",
                "max_tokens": 256,
                "reasoning_effort": "off",
                "temperature": 0.0,
            },
            timeout=timeout,
        )
        if st != 200:
            raise AssertionFailure(f"SSE completions step1 HTTP {st}: {raw[:240]}")
        if not any(e.data_raw == "[DONE]" for e in events):
            raise AssertionFailure("SSE completions missing [DONE] sentinel")
        call_id = ""
        fn_name = ""
        arg_parts: list[str] = []
        finish_reason = None
        for ev in events:
            if not isinstance(ev.data, dict):
                continue
            for ch in ev.data.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                for tc in delta.get("tool_calls") or []:
                    if tc.get("id"):
                        call_id = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        fn_name = fn["name"]
                    if isinstance(fn.get("arguments"), str):
                        arg_parts.append(fn["arguments"])
        if fn_name != "lookup_secret_badge" or not call_id:
            raise AssertionFailure(f"SSE completions did not stream tool call (fn={fn_name!r}, id={call_id!r}, finish={finish_reason!r})")
        args_str = "".join(arg_parts)
        json.loads(args_str or "{}")

        st2, _, ev2, raw2 = http_sse(
            "POST",
            f"{v1_url}/chat/completions",
            body={
                "model": model_id,
                "stream": True,
                "messages": [
                    {"role": "user", "content": "Call lookup_secret_badge for handle 'alice' right now."},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": call_id, "type": "function", "function": {"name": fn_name, "arguments": args_str}}]},
                    {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"badge": badge_value})},
                ],
                "tools": [{"type": "function", "function": tool}],
                "max_tokens": 128,
                "reasoning_effort": "off",
                "temperature": 0.0,
            },
            timeout=timeout,
        )
        if st2 != 200:
            raise AssertionFailure(f"SSE completions step2 HTTP {st2}: {raw2[:240]}")
        text_chunks = [
            (ch.get("delta") or {}).get("content", "")
            for ev in ev2
            if isinstance(ev.data, dict)
            for ch in (ev.data.get("choices") or [])
        ]
        final_txt = "".join(c for c in text_chunks if isinstance(c, str))
        if badge_value not in final_txt:
            raise AssertionFailure(f"SSE completions roundtrip missing {badge_value}: {final_txt!r}")
        return f"chunks={len(events)}+{len(ev2)}, tool={fn_name}, roundtrip={badge_value}"

    if protocol == "openai-responses":
        st, _, events, raw = http_sse(
            "POST",
            f"{v1_url}/responses",
            body={
                "model": model_id,
                "stream": True,
                "input": [{"type": "message", "role": "user", "content": "Call lookup_secret_badge for handle 'alice' right now."}],
                "tools": [{"type": "function", "name": tool["name"], "description": tool["description"], "parameters": tool["parameters"]}],
                "max_output_tokens": 256,
                "reasoning": {"effort": "off"},
                "temperature": 0.0,
            },
            timeout=timeout,
        )
        if st != 200:
            raise AssertionFailure(f"SSE responses step1 HTTP {st}: {raw[:240]}")
        ev_types = [e.data.get("type") if isinstance(e.data, dict) else e.event for e in events]
        if not any(t in ("response.completed", "response.done", "response.incomplete") for t in ev_types):
            raise AssertionFailure(f"SSE responses missing terminal event: {ev_types}")
        call_id = ""
        fn_name = ""
        arg_parts = []
        for ev in events:
            d = ev.data if isinstance(ev.data, dict) else {}
            et = d.get("type")
            if et in ("response.output_item.added", "response.output_item.done"):
                item = d.get("item") or {}
                if item.get("type") == "function_call":
                    call_id = item.get("call_id") or call_id
                    fn_name = item.get("name") or fn_name
                    if et == "response.output_item.done" and isinstance(item.get("arguments"), str) and not arg_parts:
                        arg_parts.append(item["arguments"])
            elif et == "response.function_call_arguments.delta" and isinstance(d.get("delta"), str):
                arg_parts.append(d["delta"])
            elif et == "response.function_call_arguments.done" and isinstance(d.get("arguments"), str):
                arg_parts = [d["arguments"]]
        if fn_name != "lookup_secret_badge" or not call_id:
            raise AssertionFailure(f"SSE responses missing function_call (types={ev_types})")
        args_str = "".join(arg_parts)
        json.loads(args_str or "{}")

        st2, _, ev2, raw2 = http_sse(
            "POST",
            f"{v1_url}/responses",
            body={
                "model": model_id,
                "stream": True,
                "input": [
                    {"type": "message", "role": "user", "content": "Call lookup_secret_badge for handle 'alice' right now."},
                    {"type": "function_call", "call_id": call_id, "name": fn_name, "arguments": args_str},
                    {"type": "function_call_output", "call_id": call_id, "output": json.dumps({"badge": badge_value})},
                ],
                "tools": [{"type": "function", "name": tool["name"], "description": tool["description"], "parameters": tool["parameters"]}],
                "max_output_tokens": 128,
                "reasoning": {"effort": "off"},
                "temperature": 0.0,
            },
            timeout=timeout,
        )
        if st2 != 200:
            raise AssertionFailure(f"SSE responses step2 HTTP {st2}: {raw2[:240]}")
        ev2_types = [e.data.get("type") if isinstance(e.data, dict) else e.event for e in ev2]
        if not any(t in ("response.completed", "response.done", "response.incomplete") for t in ev2_types):
            raise AssertionFailure(f"SSE responses step2 missing terminal event: {ev2_types}")
        deltas = [e.data.get("delta", "") for e in ev2 if isinstance(e.data, dict) and e.data.get("type") == "response.output_text.delta"]
        final_txt = "".join(deltas)
        if not final_txt:
            for e in ev2:
                if isinstance(e.data, dict) and e.data.get("type") == "response.completed":
                    final_txt = extract_direct_response_text("openai-responses", e.data.get("response") or {})
        if badge_value not in final_txt:
            raise AssertionFailure(f"SSE responses roundtrip missing {badge_value}: {final_txt!r}")
        return f"events={len(events)}+{len(ev2)}, call_id={call_id}, roundtrip={badge_value}"

    if protocol == "anthropic-messages":
        ant_tool = {"name": tool["name"], "description": tool["description"], "input_schema": tool["parameters"]}
        st, _, events, raw = http_sse(
            "POST",
            f"{root_url}/v1/messages",
            headers={"anthropic-version": "2023-06-01"},
            body={
                "model": model_id,
                "stream": True,
                "messages": [{"role": "user", "content": "Call lookup_secret_badge for handle 'alice' right now."}],
                "tools": [ant_tool],
                "max_tokens": 256,
                "thinking": {"type": "disabled"},
                "temperature": 0.0,
            },
            timeout=timeout,
        )
        if st != 200:
            raise AssertionFailure(f"SSE anthropic step1 HTTP {st}: {raw[:240]}")
        ev_types = [e.data.get("type") if isinstance(e.data, dict) else e.event for e in events]
        for required_ev in ("message_start", "content_block_start", "content_block_stop", "message_delta", "message_stop"):
            if required_ev not in ev_types:
                raise AssertionFailure(f"SSE anthropic missing {required_ev}: {ev_types}")

        tool_id = ""
        tool_name = ""
        arg_parts = []
        stop_reason = None
        for ev in events:
            d = ev.data if isinstance(ev.data, dict) else {}
            et = d.get("type")
            if et == "content_block_start":
                cb = d.get("content_block") or {}
                if cb.get("type") == "tool_use":
                    tool_id = cb.get("id") or ""
                    tool_name = cb.get("name") or ""
            elif et == "content_block_delta":
                delta = d.get("delta") or {}
                if delta.get("type") == "input_json_delta" and isinstance(delta.get("partial_json"), str):
                    arg_parts.append(delta["partial_json"])
            elif et == "message_delta":
                stop_reason = (d.get("delta") or {}).get("stop_reason")
        if tool_name != "lookup_secret_badge" or not tool_id:
            raise AssertionFailure(f"SSE anthropic missing tool_use block (types={ev_types}, stop={stop_reason})")
        tool_input = json.loads("".join(arg_parts) or "{}")

        st2, _, ev2, raw2 = http_sse(
            "POST",
            f"{root_url}/v1/messages",
            headers={"anthropic-version": "2023-06-01"},
            body={
                "model": model_id,
                "stream": True,
                "messages": [
                    {"role": "user", "content": "Call lookup_secret_badge for handle 'alice' right now."},
                    {"role": "assistant", "content": [{"type": "tool_use", "id": tool_id, "name": tool_name, "input": tool_input}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_id, "content": json.dumps({"badge": badge_value})}]},
                ],
                "tools": [ant_tool],
                "max_tokens": 128,
                "thinking": {"type": "disabled"},
                "temperature": 0.0,
            },
            timeout=timeout,
        )
        if st2 != 200:
            raise AssertionFailure(f"SSE anthropic step2 HTTP {st2}: {raw2[:240]}")
        text_deltas = [
            (e.data.get("delta") or {}).get("text", "")
            for e in ev2
            if isinstance(e.data, dict)
            and e.data.get("type") == "content_block_delta"
            and (e.data.get("delta") or {}).get("type") == "text_delta"
        ]
        final_txt = "".join(text_deltas)
        if badge_value not in final_txt:
            raise AssertionFailure(f"SSE anthropic roundtrip missing {badge_value}: {final_txt!r}")
        return f"events={len(events)}+{len(ev2)}, tool_id={tool_id}, roundtrip={badge_value}"

    raise ValueError(f"Unknown protocol {protocol}")


def run_s8_streaming_tools(sandbox: OmpSandbox, protocols: list[str], timeout: float) -> list[CaseResult]:
    results: list[CaseResult] = []
    for idx, proto in enumerate(protocols):
        provider = PROVIDER_BY_PROTOCOL[proto]

        def check_direct_sse(pr: str = proto) -> str:
            return _run_direct_streaming_tool_roundtrip(sandbox, pr, timeout)

        results.append(_timed_case("S8", proto, "direct SSE streaming + tool call roundtrip", check_direct_sse))

        def check_omp_tool_call(prov: str = provider, pr: str = proto, n: int = idx) -> str:
            secret_token = f"OMP_TOOL_SECRET_{pr.upper().replace('-', '_')}_{4801 + n}"
            secret_file = sandbox.cwd_dir / f"secret_{pr.replace('-', '_')}.txt"
            secret_file.write_text(f"TOKEN={secret_token}\n", encoding="utf-8")

            with OmpRpcClient(
                sandbox,
                prov,
                sandbox.model_id,
                thinking="medium",
                tools="read",
                system_prompt=(
                    "You are a tool-using test assistant. Always use the `read` tool when asked to read a file, "
                    "then output the full exact token character-for-character verbatim without abbreviating or using ellipsis."
                ),
                timeout=timeout,
            ) as rpc:
                run = rpc.prompt(
                    f"Use the read tool on `{secret_file.name}` in the workspace and output ONLY the full exact string "
                    "after `TOKEN=` character-for-character verbatim (do NOT abbreviate, shorten, or use `...` or `…`)."
                )
                if (run["result"] or {}).get("status") != "completed":
                    raise AssertionFailure(f"{pr} omp tool prompt failed: {run['result']}")

                events = run["events"]
                text_deltas = sum(
                    1
                    for ev in events
                    if ev.get("type") == "message_update"
                    and (ev.get("assistantMessageEvent") or {}).get("type") == "text_delta"
                )
                thinking_deltas = sum(
                    1
                    for ev in events
                    if ev.get("type") == "message_update"
                    and (ev.get("assistantMessageEvent") or {}).get("type") == "thinking_delta"
                )
                tool_starts = [
                    ev for ev in events if ev.get("type") == "tool_execution_start" and ev.get("toolName") == "read"
                ]
                tool_ends = [
                    ev for ev in events if ev.get("type") == "tool_execution_end" and ev.get("toolName") == "read"
                ]
                if text_deltas == 0:
                    raise AssertionFailure(f"{pr} observed 0 streamed text_delta events")
                if not tool_starts or not tool_ends:
                    raise AssertionFailure(f"{pr} missing read tool_execution_start/end events: starts={tool_starts} ends={tool_ends}")
                if not any(not ev.get("isError") for ev in tool_ends):
                    raise AssertionFailure(f"{pr} read tool returned only errors: {tool_ends}")

                msgs = rpc.get_messages()
                has_tool_result = any(
                    m.get("role") == "toolResult" and secret_token in json.dumps(m)
                    for m in msgs
                )
                if not has_tool_result:
                    raise AssertionFailure(f"{pr} toolResult message missing secret token in get_messages()")

                ans, _, _ = extract_rpc_run_text(run)
                if secret_token not in ans:
                    raise AssertionFailure(f"{pr} final omp answer missing {secret_token}: {ans!r}")
                return (
                    f"text_deltas={text_deltas}, thinking_deltas={thinking_deltas}, "
                    f"read_execs={len(tool_ends)}, token={secret_token}"
                )

        results.append(_timed_case("S8", proto, "omp RPC streaming + read tool roundtrip", check_omp_tool_call))

    return results


def _timed_case(scenario: str, protocol: str, name: str, fn: Callable[[], str]) -> CaseResult:
    t0 = time.monotonic()
    try:
        detail = fn()
        return CaseResult(scenario, protocol, name, True, time.monotonic() - t0, detail)
    except Exception as exc:  # noqa: BLE001
        return CaseResult(scenario, protocol, name, False, time.monotonic() - t0, f"{type(exc).__name__}: {exc}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end Oh My Pi (`omp`) and multi-protocol HTTP/SSE integration test suite (S1-S8)."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080",
        help="Server base URL (e.g. http://127.0.0.1:8080 or http://127.0.0.1:8080/v1). Default: %(default)s",
    )
    parser.add_argument(
        "--model",
        default="Qwen4-35B-A3B-EXL3-16GB",
        help="Model ID exposed by the server. Default: %(default)s",
    )
    parser.add_argument(
        "--protocols",
        default=",".join(PROTOCOLS),
        help=f"Comma-separated subset of protocols ({', '.join(PROTOCOLS)}). Default: all.",
    )
    parser.add_argument(
        "--scenarios",
        default=",".join(SCENARIO_IDS),
        help=f"Comma-separated subset of scenarios ({', '.join(SCENARIO_IDS)}). Default: all.",
    )
    parser.add_argument(
        "--omp-bin",
        default=None,
        help="Explicit path to `omp` binary (auto-detects PATH / ~/.bun/bin/omp).",
    )
    parser.add_argument(
        "--assets-dir",
        default=str(Path(__file__).resolve().parent / "omp_test_assets"),
        help="Directory holding test PNG/BMP assets. Default: %(default)s",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-request / per-turn timeout in seconds. Default: %(default)s",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep isolated temporary HOME/profile/session directory after completion.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print raw omp RPC stderr diagnostics.",
    )
    return parser.parse_args(argv)


def _normalize_protocols(raw: str) -> list[str]:
    items = [p.strip() for p in raw.split(",") if p.strip()]
    invalid = [p for p in items if p not in PROTOCOLS]
    if not items or invalid:
        raise ValueError(f"Invalid --protocols {raw!r}; allowed: {', '.join(PROTOCOLS)}")
    return items


def _normalize_scenarios(raw: str) -> list[str]:
    out: list[str] = []
    for tok in raw.split(","):
        s = tok.strip().upper()
        if not s:
            continue
        if s.isdigit():
            s = f"S{s}"
        if s not in SCENARIO_IDS:
            raise ValueError(f"Invalid --scenarios token {tok!r}; allowed: {', '.join(SCENARIO_IDS)}")
        if s not in out:
            out.append(s)
    if not out:
        raise ValueError("Empty --scenarios list")
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        root_url, v1_url = normalize_base_urls(args.base_url)
        protocols = _normalize_protocols(args.protocols)
        scenarios = _normalize_scenarios(args.scenarios)
        omp_bin = resolve_omp_binary(args.omp_bin)
        assets = load_test_assets(Path(args.assets_dir))
    except Exception as exc:  # noqa: BLE001
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    sandbox = OmpSandbox(omp_bin, root_url, v1_url, args.model, keep_temp=args.keep_temp)
    print(f"=== OMP Integration Harness ===")
    print(f"base_url={root_url}  v1_url={v1_url}  model={args.model}")
    print(f"protocols={protocols}  scenarios={scenarios}")
    print(f"omp_bin={omp_bin}  isolated_home={sandbox.home_dir}")

    all_results: list[CaseResult] = []
    runners: dict[str, Callable[[], list[CaseResult]]] = {
        "S1": lambda: run_s1_discovery(sandbox, protocols, args.timeout),
        "S2": lambda: run_s2_multimodal(sandbox, protocols, assets, args.timeout),
        "S3": lambda: run_s3_multiturn(sandbox, protocols, args.timeout),
        "S4": lambda: run_s4_mid_insertion(sandbox, protocols, args.timeout),
        "S5": lambda: run_s5_context_window(sandbox, protocols, args.timeout),
        "S6": lambda: run_s6_compaction(sandbox, protocols, args.timeout),
        "S7": lambda: run_s7_long_running(sandbox, protocols, args.timeout),
        "S8": lambda: run_s8_streaming_tools(sandbox, protocols, args.timeout),
    }

    try:
        for sid in scenarios:
            print(f"\n--- Running {sid} ---", flush=True)
            case_results = runners[sid]()
            all_results.extend(case_results)
            for res in case_results:
                tag = "PASS" if res.passed else "FAIL"
                print(
                    f"[{tag}] {res.scenario} | {res.protocol:<18} | {res.name} ({res.duration_s:.2f}s) -> {res.detail}",
                    flush=True,
                )
    finally:
        if args.keep_temp:
            print(f"\nKept isolated temp directory: {sandbox.tmp_dir}")
        else:
            sandbox.cleanup()

    passed_count = sum(1 for r in all_results if r.passed)
    failed_count = len(all_results) - passed_count
    print(f"\n=== Summary: {passed_count}/{len(all_results)} passed, {failed_count} failed ===")
    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
