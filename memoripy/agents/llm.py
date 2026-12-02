"""Model calls through the coding agents people already sign in to.

No API key is needed: ``claude -p`` uses the Claude Code sign-in, and
``codex exec`` uses Codex's ChatGPT sign-in (``codex login``). Each call runs
with no tools, no MCP servers and no saved session, so the model only reads
the text it is given and nothing it does is written back into the transcripts
Memoripy reads.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .home import INTERNAL_ENV


class ModelCallError(RuntimeError):
    pass


@dataclass
class Completion:
    text: str
    tokens: int            # input + output tokens the call used, as the provider reports them
    cost_usd: float | None = None


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env[INTERNAL_ENV] = "1"
    return env


class ClaudeCodeModel:
    name = "claude-code"
    default_model = "haiku"

    def __init__(self, model: str | None = None, binary: str | None = None, timeout: float = 240.0):
        self.model = model or self.default_model
        self.binary = binary or find_claude()
        self.timeout = timeout

    def available(self) -> bool:
        return bool(self.binary)

    def status(self) -> dict[str, Any]:
        if not self.binary:
            return {"name": self.name, "model": self.model, "signed_in": False, "detail": "Claude Code is not installed"}
        try:
            result = subprocess.run([self.binary, "auth", "status"], capture_output=True, text=True, timeout=15, env=_env())
            output = (result.stdout + result.stderr).strip()
            signed_in = result.returncode == 0 and "not logged in" not in output.lower()
        except (OSError, subprocess.TimeoutExpired):
            output, signed_in = "", True    # older versions have no auth command; the first call will tell
        detail = "Uses your Claude Code sign-in" if signed_in else "Run `claude` once and sign in"
        return {"name": self.name, "model": self.model, "signed_in": signed_in, "detail": detail}

    def complete(self, prompt: str, *, system: str | None = None) -> Completion:
        if not self.binary:
            raise ModelCallError("Claude Code (`claude`) is not installed")
        command = [
            self.binary, "-p", "--output-format", "json", "--model", self.model,
            "--tools", "", "--strict-mcp-config", "--no-session-persistence",
        ]
        if system:
            command += ["--system-prompt", system]
        try:
            result = subprocess.run(command, input=prompt, capture_output=True, text=True, timeout=self.timeout,
                                    env=_env(), cwd=tempfile.gettempdir())
        except subprocess.TimeoutExpired as exc:
            raise ModelCallError("Claude Code did not answer in time") from exc
        except OSError as exc:
            raise ModelCallError(f"could not start Claude Code: {exc}") from exc
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            detail = (result.stderr or result.stdout).strip().splitlines()[-1:] or ["no output"]
            raise ModelCallError(f"Claude Code failed: {detail[0][:300]}") from exc
        if payload.get("is_error") or payload.get("subtype") not in (None, "success"):
            raise ModelCallError(f"Claude Code failed: {str(payload.get('result') or payload.get('subtype'))[:300]}")
        usage = payload.get("usage") or {}
        tokens = sum(int(usage.get(key) or 0) for key in (
            "input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        return Completion(str(payload.get("result") or ""), tokens, payload.get("total_cost_usd"))


class CodexModel:
    name = "codex"
    default_model = None    # Codex's own default for the signed-in account

    def __init__(self, model: str | None = None, binary: str | None = None, timeout: float = 300.0,
                 effort: str = "low"):
        self.model = model
        self.binary = binary or find_codex()
        self.timeout = timeout
        self.effort = effort

    def available(self) -> bool:
        return bool(self.binary)

    def status(self) -> dict[str, Any]:
        if not self.binary:
            return {"name": self.name, "model": self.model, "signed_in": False, "detail": "Codex is not installed"}
        try:
            result = subprocess.run([self.binary, "login", "status"], capture_output=True, text=True, timeout=15, env=_env())
            output = (result.stdout + result.stderr).strip()
        except (OSError, subprocess.TimeoutExpired):
            output = ""
        signed_in = "logged in" in output.lower() and "not logged in" not in output.lower()
        if "chatgpt" in output.lower():
            detail = "Uses your ChatGPT sign-in"
        elif signed_in:
            detail = output.splitlines()[0][:120]
        else:
            detail = "Run `codex login` and sign in with ChatGPT"
        return {"name": self.name, "model": self.model, "signed_in": signed_in, "detail": detail}

    def complete(self, prompt: str, *, system: str | None = None) -> Completion:
        if not self.binary:
            raise ModelCallError("Codex (`codex`) is not installed")
        with tempfile.TemporaryDirectory(prefix="memoripy-codex-") as work:
            last = Path(work) / "last.txt"
            command = [
                self.binary, "exec", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config", "--ignore-rules",
                "--sandbox", "read-only", "--json", "-o", str(last),
                "-c", f'model_reasoning_effort="{self.effort}"',
                "-c", "features.apps=false", "-c", "features.browser_use=false",
            ]
            if self.model:
                command += ["-m", self.model]
            command.append("-")
            text = f"{system}\n\n{prompt}" if system else prompt
            try:
                result = subprocess.run(command, input=text, capture_output=True, text=True, timeout=self.timeout,
                                        env=_env(), cwd=work)
            except subprocess.TimeoutExpired as exc:
                raise ModelCallError("Codex did not answer in time") from exc
            except OSError as exc:
                raise ModelCallError(f"could not start Codex: {exc}") from exc
            tokens = 0
            error = None
            for line in result.stdout.splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("type") == "turn.completed":
                    usage = event.get("usage") or {}
                    tokens += int(usage.get("input_tokens") or 0) + int(usage.get("output_tokens") or 0)
                elif event.get("type") in ("turn.failed", "error"):
                    error = str((event.get("error") or {}).get("message") or event.get("message") or "failed")
            answer = last.read_text(encoding="utf-8") if last.exists() else ""
            if result.returncode != 0 or (error and not answer):
                detail = error or (result.stderr.strip().splitlines() or ["failed"])[-1]
                raise ModelCallError(f"Codex failed: {detail[:300]}")
            return Completion(answer, tokens, None)


def find_claude() -> str | None:
    override = os.environ.get("MEMORIPY_CLAUDE_BIN")
    if override:
        return override
    found = shutil.which("claude")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "claude"
    return str(candidate) if candidate.exists() else None


def find_codex() -> str | None:
    """``codex`` on PATH, else the copy bundled with the ChatGPT app or the VS Code extension."""

    override = os.environ.get("MEMORIPY_CODEX_BIN")
    if override:
        return override
    found = shutil.which("codex")
    if found:
        return found
    patterns = [
        str(Path.home() / ".vscode" / "extensions" / "openai.chatgpt-*" / "bin" / "*" / "codex"),
        str(Path.home() / ".cursor" / "extensions" / "openai.chatgpt-*" / "bin" / "*" / "codex"),
        "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex",
        "/Applications/Codex.app/Contents/Resources/codex",
    ]
    for pattern in patterns:
        matches = sorted(glob.glob(pattern), key=lambda item: os.path.getmtime(item), reverse=True)
        for match in matches:
            if os.access(match, os.X_OK) and Path(match).is_file():
                return match
    return None


def choose_model(preference: str = "auto", model: str | None = None) -> ClaudeCodeModel | CodexModel | None:
    """The model behind memory extraction. ``auto`` prefers Claude Code, then Codex."""

    preference = (preference or "auto").lower()
    if preference in ("none", "off", "deterministic"):
        return None
    if preference in ("claude", "claude-code"):
        return ClaudeCodeModel(model)
    if preference == "codex":
        return CodexModel(model)
    claude = ClaudeCodeModel(model)
    if claude.available():
        return claude
    codex = CodexModel(model)
    if codex.available():
        return codex
    return None
