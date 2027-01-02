"""A run's report: how an agent went from a request to a scene, for feedback to Physicl.

Built at the end of a run, from the scene's folder and the agent's Claude Code session file; nothing is sent:

    python -m generator_jukebox.report build [--transcript SESSION.jsonl] [--rating good|usable|poor] [--note "..."]

From the session: the request, the catalogue calls, each version of the script, each render the agent looked at,
and the agent's own words: its plan, the script's docstring (the element table, with a `Fit` column: good,
acceptable, poor, stand-in, missing), and in its messages, under headings the report picks up, `Critique, round N`
(after each render, with `Overall: yes|partly|no`), `Gaps` and `Obstacles` (`Brief`, `Selection` and `Helpers` too,
when written). From the folder: the final
script, renders, `.scene.json`, seeds and the run's log. `build` writes `report/index.html` (one self-contained page)
and `report/feedback.md`, with home paths, emails and token-shaped strings redacted. Without a transcript, the
newest Claude Code session that worked in the folder is used.
"""

from __future__ import annotations

import argparse
import base64
import difflib
import html
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from . import __version__

REPORT = "report"
VIEWS = ("3q", "top", "front")
HELPERS = ("fill", "pour", "scatter", "rows", "stack", "palletize", "slots", "hang")
RATINGS = ("good", "usable", "poor")
SECTIONS = ("Brief", "Selection", "Helpers", "Critique", "Gaps", "Obstacles")
DOC_PATH = re.compile(r"(?:docs|examples|references|templates|tools)/[\w./-]+\.(?:md|py)|AGENTS\.md|README\.md|SKILL\.md")


def _dir(scene: str | os.PathLike[str] | None) -> Path:
    return Path(scene or ".").resolve()


def _git(*args: str) -> str:
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def environment() -> dict[str, str]:
    """What the run used: Python, the system, the engine and renderer versions, and the clone the package runs
    from (its commit and branch, "modified" when its docs, skill or code differ from that commit)."""
    from importlib.metadata import PackageNotFoundError, version

    env = {"python": platform.python_version(), "system": platform.platform(terse=True)}
    for pkg in ("mujoco", "usd-core", "coacd", "bpy", "isaacsim"):
        try:
            env[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    root = _git("-C", str(Path(__file__).resolve().parent), "rev-parse", "--show-toplevel")
    if root:
        head = _git("-C", root, "rev-parse", "--short", "HEAD")
        dirty = _git("-C", root, "status", "--porcelain", "--", "docs", "AGENTS.md", ".claude", "src", "examples")
        env["clone"] = head + (" (modified)" if dirty else "")
        env["branch"] = _git("-C", root, "rev-parse", "--abbrev-ref", "HEAD")
    return env



def placing(log: Path) -> list[str]:
    """What a run's log says happened: each helper call's result (placed, skipped), settle, check, and the
    warnings of the placing and the check, in order."""
    out: list[str] = []
    if not log.exists():
        return out
    for line in log.read_text().splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        msg, lvl = d.get("message", ""), d.get("level")
        if not d.get("logger", "generator_jukebox.place").endswith("place"):
            continue
        if (lvl == "INFO" and re.match(rf"({'|'.join(HELPERS)}) on |settle|check: ", msg)) or lvl in ("WARNING", "ERROR"):
            if msg not in out:
                out.append(msg)
    return out


def _when(t: str) -> float:
    from datetime import datetime

    return datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()


def script_steps(log: Path) -> list[tuple[str, float]]:
    """How long a scene script's run took, step by step, from its log's times: fetching objects from the service,
    each helper call, to_stage, settle, check, save (each step: the time since the one before; the same step again
    right after is added to it, with the number of calls for a helper); then the total."""
    rows: list[tuple[str, float]] = []
    if not log.exists():
        return rows
    first = prev = None
    calls = 1
    for line in log.read_text().splitlines():
        try:
            d = json.loads(line)
            t = _when(d["time"])
        except (ValueError, KeyError):
            continue
        first = first if first is not None else t
        msg = d.get("message", "")
        if d.get("level") != "INFO":
            continue
        m = re.match(rf"({'|'.join(HELPERS)}) on (.+?): ", msg)                  # a holder's name may have spaces
        label = ("connect" if msg.startswith("connected to ") else "fetch objects" if msg.startswith("service: ")
                 else f"{m.group(1)} on {m.group(2)}" if m else "to_stage" if re.match(r"to_stage: .* colliders in", msg)
                 else "check" if msg.startswith("bump test")
                 else msg.split(" ", 1)[0].rstrip(":") if re.match(r"(settle|check|save)\b", msg) else None)
        if label:
            took = t - (prev if prev is not None else first)
            if rows and re.sub(r" x\d+$", "", rows[-1][0]) == label:
                calls += 1
                rows[-1] = (f"{label} x{calls}" if m else label, rows[-1][1] + took)
            else:
                calls = 1
                rows.append((label, took))
            prev = t
    if rows and first is not None and prev is not None:
        rows.append(("total", prev - first))
    return rows


HEREDOC = re.compile(r"(<<-?\s*['\"]?(\w+)['\"]?[^\n]*\n).*?\n\s*\2\b", re.S)
PY_FILE = re.compile(r"(?:python[\d.]*[\"']?|(?:^|[;&|(]|\b(?:time|do|then))[ \t]*[\"']?\$\{?\w+\}?[\"']?)"     # also `$PY x.py`
                     r"[ \t]+(?:-\w+[ \t]+)*[\"']?([^\s;&|()<>\"']+\.py)\b", re.M)


def _command_kind(cmd: str, wrappers: dict[str, str] | None = None) -> str | None:
    """"running the scene script", "rendering", or both, for a shell command that does it: directly, through a shell
    script the agent wrote (`wrappers`: name to text), or by waiting for one started before (`pgrep -f`). None for any
    other command, a script of `scratch/` included."""
    import posixpath

    wrappers = wrappers or {}
    shell = HEREDOC.sub(r"\1", cmd)                                       # what it runs, not the files it writes
    parts = [shell, *(HEREDOC.sub(r"\1", w) for w in _wrapped(shell, wrappers))]
    for waited in re.findall(r"pgrep\s+(?:-\w+\s+)*[\"']?([^\"'\n;&|)]+)", shell):
        parts += [f"python {waited}", *(w for n, w in wrappers.items() if re.search(rf"(?<![\w.]){re.escape(n)}", waited))]
    run = render = False
    for part in parts:
        for m in PY_FILE.finditer(part):
            cds = re.findall(r"\bcd[ \t]+[\"']?([^\s;&|)\"']+)", part[:m.start()])
            where = posixpath.normpath(posixpath.join(*cds, m.group(1)))
            if re.match(r"render\w*\.py$", posixpath.basename(where)):
                render = True
            elif "scratch" not in where.split("/")[:-1]:
                run = True
    return ("running the scene script, then rendering" if run and render else "running the scene script" if run
            else "rendering" if render else None)


def _tool_kind(name: str, inp: Any, wrappers: dict[str, str] | None = None) -> str:
    text = json.dumps(inp)
    if name in ("Write", "Edit", "NotebookEdit"):
        return "writing files"
    if name == "Read" and re.search(r"\.(png|jpe?g)\b", text):
        return "looking at renders"
    if name in ("Read", "Grep", "Glob"):
        return "reading docs and code"
    if name in ("Agent", "Task"):
        return "the critic and other agents"
    if name == "Bash":
        cmd = str(inp.get("command", "")) if isinstance(inp, dict) else ""
        if kind := _command_kind(cmd, wrappers):
            return kind
        if "generator_jukebox.report" in text:
            return "report commands"
        if re.search(r"\bsleep\s+\d{2,}", cmd):
            return "waiting (sleep)"
        if "scratch/" in text or re.search(r"objects\(|describe\(|dimensions\(", text):
            return "catalogue and size checks"
        if re.search(r"\b(cat|sed|head|grep|ls)\b", text):
            return "reading docs and code"
    return "other"


def _service(log: Path) -> dict[str, Any]:
    """What the run's log says about the service and the check: object requests per generator (an object
    placed on a stage is asked twice: its GLB, then its USD), the service summary lines, the server, the check
    results and what it removed."""
    out: dict[str, Any] = {"requests": {}, "summary": [], "server": None, "check": [], "removed": [], "objects": []}
    if not log.exists():
        return out
    gens: Counter[str] = Counter()
    for line in log.read_text().splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        msg = d.get("message", "")
        if d.get("event") == "instance":
            out["objects"].append({k: d.get(k) for k in ("slug", "format", "hash", "seed", "request_id")})
        m = re.match(r"POST /objects/(.+?)/instances ok", msg)
        if m:
            gens[m.group(1).replace("%2F", "/")] += 1
        elif msg.startswith("service: "):
            out["summary"].append(msg)
        elif msg.startswith("connected to "):
            out["server"] = msg.split(": ", 1)[-1]
        elif msg.startswith("check: ") and d.get("level") == "INFO":
            out["check"].append(msg)
        elif "check" in msg and d.get("level") == "WARNING" and "remov" in msg:
            out["removed"].append(msg)
    out["requests"] = dict(gens)
    return out


# -- the transcript ----------------------------------------------------------------------------------------------
def _users_words(text: str) -> str:
    """A user message as the user typed it: the skill's command (`/jukebox-scene Build...`), which Claude Code stores
    in tags, is the words after its name. Other tagged messages (commands, harness notices) are not the user's: ""."""
    text = text.strip()
    if not text.startswith("<"):
        return text
    name = re.search(r"<command-name>/?(?:[\w.-]+:)?([\w.-]+)</command-name>", text)
    args = re.search(r"<command-args>(.*)</command-args>", text, re.S)
    return args.group(1).strip() if name and args and name.group(1) == "jukebox-scene" else ""


def read_transcript(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Models, tokens, duration (without the waits for the user's next message) and the steps of a Claude Code
    session file (one JSON object per line), with the session's subagents (`<session>/subagents/*.jsonl`) counted in, each request once; the failed calls, the docs
    and examples the calls read, and what the user said after the request."""
    path = Path(path)
    files = [path] + sorted(path.with_suffix("").glob("subagents/*.jsonl"))
    models: dict[str, Counter[str]] = {}
    tools: Counter[str] = Counter()
    steps: list[dict[str, str]] = []
    times: list[str] = []
    session = harness = None
    agent: dict[str, str] = {}
    calls: dict[str, str] = {}
    started: dict[str, tuple[float, str]] = {}
    wrappers: dict[str, str] = {}              # the shell scripts the agent wrote
    tool_time: Counter[str] = Counter()
    failures: list[dict[str, str]] = []
    docs: list[str] = []
    said: list[str] = []
    events: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    answers: dict[str, tuple[str, str | None]] = {}     # by Agent call or agent id: an answer given outside the call
    busy: list[tuple[float, float]] = []       # each tool call, start to end
    waits: list[tuple[float, float]] = []      # the agent had finished, until the user's next message
    last = None
    for f in files:
        seen: set[str] = set()
        for line in f.read_text().splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            session = session or (d.get("sessionId") if f == path else None)
            harness = harness or (d.get("version") if f == path and d.get("type") in ("user", "assistant") else None)
            if f == path and d.get("cwd") and "kind" not in agent:
                agent.update(kind="subagent" if d.get("isSidechain") else "session", cwd=d["cwd"])
            if d.get("timestamp"):
                times.append(d["timestamp"])
            who, answer = _notice(d) if f == path else (None, "")
            if who and answer and not ELSEWHERE.match(answer):
                answers.setdefault(who, (answer, d.get("timestamp")))               # the notice comes several times
            msg = d.get("message")
            if d.get("isCompactSummary") or not isinstance(msg, dict):      # Claude Code's own summary, not the user
                continue
            content = msg.get("content") if isinstance(msg.get("content"), list) else []
            if f == path and d.get("timestamp"):
                now = _when(d["timestamp"])
                if d.get("type") == "user" and not d.get("isMeta") and last is not None and not started:
                    words = msg["content"] if isinstance(msg.get("content"), str) else next(
                        (b.get("text", "") for b in content if b.get("type") == "text"), "")
                    if _users_words(words):
                        waits.append((last, now))
                last = now
            if d.get("type") == "assistant":
                rid = d.get("requestId") or msg.get("id") or line[:64]
                if rid not in seen and msg.get("usage"):
                    seen.add(rid)
                    c = models.setdefault(msg.get("model") or "?", Counter())
                    c["requests"] += 1
                    for k, v in msg["usage"].items():
                        if isinstance(v, int):
                            c[k] += v
                for b in content:
                    if b.get("type") == "text" and b.get("text", "").strip() and f == path:
                        steps.append({"kind": "text", "text": b["text"]})
                        events.append({"kind": "text", "time": d.get("timestamp"), "text": b["text"]})
                    elif b.get("type") == "tool_use" and b.get("id") not in calls:
                        tools[b.get("name", "?")] += 1
                        calls[b.get("id")] = f"{b.get('name')}: {_short(b.get('input'), 160)}"
                        wrappers.update(_shell_files(b.get("name", ""), b.get("input")))
                        if d.get("timestamp") and b.get("id"):
                            started[b["id"]] = (_when(d["timestamp"]), _tool_kind(b.get("name", ""), b.get("input"), wrappers))
                        for doc in DOC_PATH.findall(json.dumps(b.get("input"))):
                            if doc not in docs:
                                docs.append(doc)
                        if f == path:
                            steps.append({"kind": "call", "text": f"{b.get('name')}: {_short(b.get('input'))}"})
                            ev = _event(b, d.get("timestamp"))
                            if ev:
                                events.append(ev)
                                by_id[b.get("id")] = ev
            elif d.get("type") == "user" and f == path:
                for b in content:
                    loaded = re.match(r"Base directory for this skill: (\S*jukebox-scene)\n\n", b.get("text") or "")
                    if loaded and "skill_dir" not in agent:
                        agent.update(skill_dir=loaded.group(1), skill_text=b["text"][loaded.end():])
                    if b.get("type") == "image" and not d.get("isMeta"):
                        events.append({"kind": "input", "time": d.get("timestamp"), "images": [_image(b)]})
                    if b.get("type") == "tool_result":
                        text = _short(b.get("content"), 400)
                        ev = by_id.get(b.get("tool_use_id"))
                        elsewhere = ELSEWHERE.match(_text(b.get("content")))
                        if ev and ev["kind"] == "agent" and elsewhere:
                            ev.update(elsewhere=True, returned=d.get("timestamp"), call=b["tool_use_id"],
                                      agent_id=elsewhere.group(1), background="launched" in elsewhere.group(0))
                        elif ev and ev["kind"] in ("bash", "agent"):
                            ev["output"] = redact(_text(b.get("content")))[-20000:]
                        elif ev and ev["kind"] == "look" and isinstance(b.get("content"), list):
                            ev["images"] = [_image(x) for x in b["content"] if x.get("type") == "image"]
                        if b.get("tool_use_id") and b["tool_use_id"] in started and d.get("timestamp"):
                            t0, kind = started.pop(b["tool_use_id"])
                            tool_time[kind] += max(0.0, _when(d["timestamp"]) - t0)
                            busy.append((t0, _when(d["timestamp"])))
                        steps.append({"kind": "result", "text": text})
                        if b.get("is_error") or re.search(r"Traceback|\bError\b|[Ee]xit code [1-9]", text):
                            failures.append({"call": calls.get(b.get("tool_use_id"), "?"), "error": _short(text, 240)})
                    elif b.get("type") == "text" and not d.get("isMeta") and b.get("text", "").strip():
                        said.append(b["text"].strip())
                if isinstance(msg.get("content"), str) and not d.get("isMeta") and msg["content"].strip():
                    said.append(msg["content"].strip())
                    if len(steps) == 0:
                        steps.append({"kind": "prompt", "text": msg["content"]})
    for ev in by_id.values():
        if ev.get("elsewhere"):
            answer, when = answers.get(ev["call"]) or answers.get(ev["agent_id"]) or _own_answer(ev["agent_id"], path)
            ev.update(output=redact(answer)[-20000:], answered=when)
            if ev["background"] and when and ev.get("returned"):         # its time runs to its answer, not its launch
                a, b = _when(ev["returned"]), _when(when)
                tool_time[_tool_kind("Agent", {})] += max(0.0, b - a)
                busy.append((a, max(a, b)))
    times.sort()
    secs = 0.0
    if len(times) > 1:
        from datetime import datetime
        t0, t1 = (datetime.fromisoformat(t.replace("Z", "+00:00")) for t in (times[0], times[-1]))
        secs = (t1 - t0).total_seconds() - sum(b - a for a, b in waits)
    tools_secs, end = 0.0, 0.0                                           # parallel calls counted once
    for a, b in sorted(busy):
        tools_secs += max(0.0, b - max(a, end))
        end = max(end, b)
    said = [w for w in map(_users_words, said) if w]                     # without the harness's notices
    return {"session_id": session, "harness": harness, "agent": agent, "models": {m: dict(c) for m, c in models.items()},
            "tools": dict(tools), "seconds": secs, "waits": waits, "tools_busy": tools_secs,
            "tool_seconds": dict(tool_time), "steps": steps, "failures": failures, "docs": docs, "prompt": said[0] if said else "",
            "user_messages": said[1:], "events": events}


# What the Agent tool returns, with the agent's id, when the answer is not in its result: the agent runs in the
# background and answers later, or its answer was sent as a message.
ELSEWHERE = re.compile(r"\s*(?:Async agent launched|This agent's report was delivered to you as a message)"
                       r".*?(?:agentId: ([\w-]+)|\Z)", re.S)


def _notice(d: dict[str, Any]) -> tuple[str | None, str]:
    """(whose, the answer) when this line of the session brings the answer of an agent outside its call's result:
    Claude Code's notice that a background agent has finished (whose: the id of the Agent call), or the agent's own
    message (the agent's id). (None, "") for any other line."""
    msg = d.get("message") if isinstance(d.get("message"), dict) else {}
    at = d.get("attachment") if isinstance(d.get("attachment"), dict) else {}
    texts = [d.get("content"), at.get("prompt"), msg.get("content")]
    if isinstance(msg.get("content"), list):
        texts += [b.get("text") for b in msg["content"] if isinstance(b, dict) and b.get("type") == "text"]
    for t in texts if d.get("type") in ("queue-operation", "attachment", "user") else ():
        if not isinstance(t, str):
            continue
        if m := re.match(r'\s*<agent-message from="([^"]+)">\n(.*?)(?:\n</agent-message>|\Z)', t, re.S):
            return m.group(1), m.group(2)
        if re.match(r"\s*(\[SYSTEM NOTIFICATION.*?)?<task-notification>", t, re.S):
            call = re.search(r"<tool-use-id>([^<]+)</tool-use-id>", t)
            answer = re.search(r"<result>(.*)</result>", t, re.S)
            return (call.group(1) if call else None), (answer.group(1).strip() if answer else "")
    return None, ""


def _own_answer(agent_id: str | None, session: Path) -> tuple[str, str | None]:
    """(the answer, its time) from the agent's own file, `<session>/subagents/agent-<id>.jsonl`, when the session
    does not have it: the last report it handed back, else its last message unless that one is still calling a tool."""
    name = f"agent-{agent_id}.jsonl"
    f = next((x for x in (session.with_suffix("") / "subagents" / name, session.parent / name) if x.exists()), None)
    handed, last = ("", None), ("", None)
    for line in f.read_text().splitlines() if f else []:
        try:
            d = json.loads(line)
        except ValueError:
            continue
        content = (d.get("message") or {}).get("content") if d.get("type") in ("assistant", "user") else None
        if not isinstance(content, list):
            continue
        calls = [b for b in content if b.get("type") == "tool_use"]
        for b in calls:
            if b.get("name") == "SubagentHandback" and (b.get("input") or {}).get("message"):
                handed = (str(b["input"]["message"]), d.get("timestamp"))
        last = ("", None) if calls or d["type"] == "user" else (_text(content).strip(), d.get("timestamp"))
    return handed if handed[0] else last


def _event(b: dict[str, Any], when: str | None) -> dict[str, Any] | None:
    """A call the report follows: a file written or edited, a shell command, an image looked at."""
    name, inp = b.get("name"), b.get("input") or {}
    if name == "Write":
        return {"kind": "write", "time": when, "path": inp.get("file_path", ""), "content": inp.get("content", "")}
    if name == "Edit":
        return {"kind": "edit", "time": when, "path": inp.get("file_path", ""), "old": inp.get("old_string", ""),
                "new": inp.get("new_string", ""), "all": bool(inp.get("replace_all"))}
    if name == "Bash":
        return {"kind": "bash", "time": when, "command": inp.get("command", ""), "output": ""}
    if name in ("Agent", "Task"):
        return {"kind": "agent", "time": when, "agent": inp.get("subagent_type") or "general-purpose",
                "model": inp.get("model"), "prompt": inp.get("prompt", ""), "output": ""}
    if name == "Read" and re.search(r"\.(png|jpe?g)$", inp.get("file_path", ""), re.I):
        return {"kind": "look", "time": when, "path": inp["file_path"], "images": []}
    return None


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(x.get("text", "") for x in content if isinstance(x, dict))
    return content if isinstance(content, str) else ""


def _image(block: dict[str, Any]) -> tuple[str, str]:
    src = block.get("source") or {}
    return src.get("media_type", "image/png"), src.get("data", "")


def _short(v: Any, n: int = 300) -> str:
    if isinstance(v, list):
        v = " ".join(x.get("text", f"[{x.get('type')}]") if isinstance(x, dict) else str(x) for x in v)
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    s = redact(" ".join(s.split()))                      # before the cut: half a path or a token is not recognised
    return s if len(s) <= n else s[:n] + " …"


# -- redaction ---------------------------------------------------------------------------------------------------
_RULES = [
    (re.compile(r"eyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]{8,}"), "[redacted token]"),                       # JWT
    (re.compile(r"(?i)\b(api[_-]?key|token|secret|password|authorization)(\s*[=:]\s*|\s+)(bearer\s+)?[^\s'\"]{12,}"),
     r"\1\2[redacted]"),
    (re.compile(r"\b(sk|pk|ghp|gho|xox[bp])[-_][A-Za-z0-9_-]{16,}"), "[redacted token]"),
    (re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+"), "[redacted email]"),
    (re.compile(r"\S*\.env\b\S*"), "[redacted .env path]"),
    (re.compile(r"(?<![\w/.-])(?=[A-Za-z0-9_-]*\d)(?=[A-Za-z0-9_-]*[A-Za-z])[A-Za-z0-9_-]{40,}(?![\w/.-])"),
     "[redacted]"),
]


def redact(text: str) -> str:
    """Home paths as `~`, and emails, token-shaped strings and `.env` paths replaced: applied to everything a
    report shows."""
    home = str(Path.home())
    text = text.replace(home, "~")
    for rx, sub in _RULES:
        text = rx.sub(sub, text)
    return text


# -- the page ----------------------------------------------------------------------------------------------------
def _inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    return re.sub(r"(?<![\w*])_([^_]+)_(?![\w*])", r"<i>\1</i>", s)


def md_html(md: str) -> str:
    """The markdown the report's parts use (headings, paragraphs, lists, tables, code blocks) as HTML."""
    out: list[str] = []
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            out.append("<pre><code>" + html.escape("\n".join(lines[i + 1:j])) + "</code></pre>")
            i = j + 1
            continue
        m = re.match(r"(#{1,4}) (.*)", line)
        if m:
            lvl = min(len(m.group(1)) + 1, 5)
            out.append(f"<h{lvl}>{_inline(m.group(2))}</h{lvl}>")
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            head, *body = rows or [[]]
            out.append("<table><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in head) + "</tr>" + "".join(
                "<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in body) + "</table>")
            continue
        elif re.match(r"\s*([-*]|\d+\.) ", line):
            tag = "ol" if re.match(r"\s*\d+\.", line) else "ul"
            items = []
            while i < len(lines) and re.match(r"\s*([-*]|\d+\.) ", lines[i]):
                items.append(re.sub(r"\s*([-*]|\d+\.) ", "", lines[i], count=1))
                i += 1
            out.append(f"<{tag}>" + "".join(f"<li>{_inline(x)}</li>" for x in items) + f"</{tag}>")
            continue
        elif line.strip():
            para = [line]
            while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"(#|\||```|\s*([-*]|\d+\.) )", lines[i + 1]):
                i += 1
                para.append(lines[i])
            out.append("<p>" + _inline(" ".join(para)) + "</p>")
        i += 1
    return "\n".join(out)


def _img(path: Path, alt: str) -> str:
    raw = path.read_bytes()
    mime = "image/jpeg" if raw[:3] == b"\xff\xd8\xff" else "image/png"
    data = base64.b64encode(raw).decode()
    return f'<figure><img alt="{html.escape(alt)}" src="data:{mime};base64,{data}"><figcaption>{html.escape(alt)}</figcaption></figure>'


def _fold(title: str, body: str, lang: str = "") -> str:
    return f"<details><summary>{html.escape(title)}</summary><pre><code>{html.escape(body)}</code></pre></details>"



CSS = """*{box-sizing:border-box}body{margin:0;background:#fbfbfb;color:#282a30;font:14px/1.6 Inter,-apple-system,
"Segoe UI",system-ui,sans-serif;-webkit-font-smoothing:antialiased}
.top{height:44px;display:flex;align-items:center;gap:8px;padding:0 20px;border-bottom:1px solid #e9e9ec;background:#fff;
color:#6b6f76;font-size:13px}.top b{color:#282a30;font-weight:500}.sep{color:#c4c6cb}
.wrap{display:flex;min-height:calc(100vh - 44px)}main{flex:1;min-width:0;padding:32px 56px 80px;background:#fff}
.inner{max-width:860px;margin:0 auto}aside{width:300px;flex:none;border-left:1px solid #e9e9ec;padding:20px 16px;
background:#fbfbfb;font-size:13px}
h1{font-size:24px;font-weight:600;line-height:1.3;margin:4px 0 6px;letter-spacing:-.01em}
.sub{color:#8a8f98;font-size:13px;margin-bottom:24px}
h2{font-size:18px;font-weight:600;margin:28px 0 8px}h3{font-size:15px;font-weight:600;margin:20px 0 6px}
h4,h5{font-size:14px;font-weight:600;margin:16px 0 4px}p{margin:6px 0}ul,ol{margin:6px 0;padding-left:22px}
code{font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace;background:#f2f2f4;border-radius:4px;padding:1px 4px}
pre{background:#f7f7f8;border:1px solid #ececef;border-radius:6px;padding:10px 12px;overflow:auto;margin:6px 0}
pre code{background:none;padding:0;font-size:12px}
blockquote{margin:8px 0;padding:2px 12px;border-left:3px solid #d8d9dd;color:#3c3f46}
table{border-collapse:collapse;margin:8px 0;font-size:13px;width:100%}td,th{border:1px solid #e6e6e9;padding:5px 8px;
text-align:left;vertical-align:top}th{background:#f7f7f8;font-weight:500}
figure{display:inline-block;width:calc(50% - 6px);margin:6px 8px 6px 0;vertical-align:top}figure:nth-of-type(2n){margin-right:0}
figure img{width:100%;border-radius:6px;border:1px solid #e6e6e9;display:block}figcaption{font-size:12px;color:#8a8f98;margin-top:3px}
details{margin:6px 0}details>summary{cursor:pointer;list-style:none;font-weight:500;padding:3px 0;color:#282a30}
details>summary::-webkit-details-marker{display:none}details>summary:before{content:"\\25B8";display:inline-block;
width:16px;color:#8a8f98;transition:transform .1s}details[open]>summary:before{transform:rotate(90deg)}
details.section>summary{font-size:18px;font-weight:600;margin-top:22px}details>div{padding-left:16px}
.callout{background:#fff4e5;border:1px solid #f5d9b0;border-radius:6px;padding:8px 12px;margin:8px 0;color:#7a4a00}
.prop{display:flex;padding:5px 4px;border-radius:4px}.prop:hover{background:#f0f0f2}.prop .k{width:96px;flex:none;color:#8a8f98}
.prop .v{flex:1;min-width:0;overflow-wrap:anywhere}.chip{display:inline-block;border:1px solid #e1e2e5;border-radius:12px;
padding:0 8px;margin:0 4px 4px 0;font-size:12px;background:#fff}.dot{display:inline-block;width:8px;height:8px;
border-radius:50%;margin-right:6px;background:#bec2c8}.dot.draft{background:transparent;border:1.5px dashed #9a9ea6}.dot.sent{background:#2e9d5b}.dot.failed{background:#d1453b}
.side-h{color:#8a8f98;font-size:12px;font-weight:500;margin:16px 4px 4px}.step{font:12px ui-monospace,Menlo,monospace;
margin:2px 0;white-space:pre-wrap;overflow-wrap:anywhere}.step.call{color:#3b5bdb}.step.result{color:#8a8f98}
.step.text{color:#282a30}.fit-good{background:#e7f6ec;border-color:#bfe5cb}
.fit-acceptable{background:#eef3fd;border-color:#c9d8f7}.fit-poor,.fit-missing{background:#fdecec;border-color:#f3c4c4}
.fit-stand-in{background:#fff4e5;border-color:#f5d9b0}.v-yes,.r-good{background:#e7f6ec;border-color:#bfe5cb}
.v-partly,.r-usable{background:#fff4e5;border-color:#f5d9b0}.v-no,.r-poor{background:#fdecec;border-color:#f3c4c4}
.user{background:#f4f6fd;border:1px solid #d9e0f7;border-radius:6px;padding:8px 12px;margin:10px 0}
.small{font-size:13px;color:#555}"""


FITS = ("good", "acceptable", "poor", "stand-in", "missing")


def fit_summary(selection: str) -> dict[str, int]:
    """The fit verdicts in `selection.md`'s table (the first word of its Fit column), counted."""
    counts: dict[str, int] = {}
    col = None
    for line in selection.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip().strip("`*_ ").lower() for c in line.strip().strip("|").split("|")]
        if col is None:
            col = next((i for i, c in enumerate(cells) if c.startswith("fit")), None)
            continue
        if col is None or col >= len(cells) or all(re.fullmatch(r":?-+:?", c) for c in cells):
            continue
        word = re.split(r"[\s:;,.(]", cells[col] + " ", maxsplit=1)[0]
        word = word if word in FITS else "unrated"
        counts[word] = counts.get(word, 0) + 1
    return counts


def skill_check(agent: dict[str, str]) -> str:
    """Whether the skill the agent followed is this clone's `SKILL.md` as it is now: "same", "differs", or "not
    loaded" (a session or subagent follows the copy loaded when its session started, from the folder it started in)."""
    if not agent.get("skill_text"):
        return "not loaded"
    root = _git("-C", str(Path(__file__).resolve().parent), "rev-parse", "--show-toplevel")
    mine = Path(root or ".") / ".claude/skills/jukebox-scene/SKILL.md"
    if not mine.exists():
        return "differs"
    body = re.sub(r"^---\n.*?\n---\n", "", mine.read_text(), flags=re.S).strip()
    return "same" if body in agent["skill_text"] else "differs"


def _headline(prompt: str) -> str:
    """The request in one line for the title: the first sentence of its first paragraph (or line) that is not about
    the setup (the token, the clone, environment variables), without an opening like "Build this mini-scene with
    generator-jukebox:"."""
    setup = re.compile(r"(?i:\b(?:token|clone|environment|venv)\b|https?://)|\b[A-Z]+_[A-Z_]+\b")
    paras = [p.strip() for p in re.split(r"\n\s*\n", redact(prompt)) if p.strip()]
    lines = [x for p in paras for x in ([p] if not setup.search(p) else p.splitlines())]
    first = next((x for x in lines if x.strip() and not setup.search(x)), min(paras, key=len) if paras else "")
    first = re.sub(r"~?/(?:[\w.-]+/)+([\w.-]*\w)", r"\1", " ".join(first.split()))         # a path: its last name
    first = re.sub(r"^[^:.]*\b(?:scene|generator-jukebox|jukebox)\b[^:.]*:\s+(?=\S)", "", first, flags=re.I)
    first = re.split(r"(?<=[^\W\d_]{2})[.!?]\s", first, maxsplit=1)[0].rstrip(". ")
    return first if len(first) <= 100 else first[:99].rsplit(" ", 1)[0].rstrip(",;:") + "…"


# -- what the agent said, and its rounds ------------------------------------------------------------------------
def sections(text: str) -> list[tuple[str, str, str]]:
    """The headed sections an agent writes in its messages (`### Brief`, `### Critique, round 2`...): (name, heading,
    body), the body running to the next heading of the same or a higher level. A line that is only bold text
    (`**Gaps**`) counts as a heading too, below `###`."""
    text = re.sub(r"^[ \t]*\*\*([^*\n]+?)\*\*:?[ \t]*(\([^)\n]*\))?[ \t]*:?[ \t]*$", r"#### \1", text, flags=re.M)
    parts = re.split(r"^(#{1,5})[ \t]+(.+?)[ \t]*$", text, flags=re.M)
    out = []
    i = 1
    while i < len(parts):
        level, title = len(parts[i]), parts[i + 1].strip().strip("*_ ")
        name = next((s for s in SECTIONS if title.lower().startswith(s.lower())
                     or (s == "Gaps" and re.search(r"\bgaps\b", title, re.I))), None)
        body, j = parts[i + 2], i + 3
        while j < len(parts) and len(parts[j]) > level:
            body += f"{parts[j]} {parts[j + 1]}{parts[j + 2]}"
            j += 1 * 3
        if name:
            out.append((name, title, body.strip()))
        i = j if name else i + 3
    return out


def _without(text: str, names: tuple[str, ...]) -> str:
    """The text without its sections of these names (shown elsewhere in the report)."""
    lines, skip = [], 0
    for line in text.splitlines():
        h = re.match(r"(#{1,5})[ \t]+\S", line) or re.match(r"[ \t]*\*\*[^*\n]+\*\*:?[ \t]*(\([^)]*\))?[ \t]*:?[ \t]*$", line)
        if h:
            level = len(h.group(1)) if line.startswith("#") else 4
            if not skip or level <= skip:
                found = sections(line)
                skip = level if found and found[0][0] in names else 0
        if not skip:
            lines.append(line)
    return "\n".join(lines).strip()


def _is_script_run(cmd: str, script: str) -> bool:
    """The command runs the scene script (also when the same command then renders it)."""
    cmd = re.sub(r"\S*render_stage\.py[^\n;&|]*", "", cmd)
    python = r"(?:python\S*|(?:^|[;&|(]|\btime)[ \t]*\$\{?\w+\}?)"         # also `$PY scene.py`
    return re.search(rf"{python}\s+(\S*/)?{re.escape(script)}\b", cmd, re.M) is not None


def _is_render(cmd: str) -> bool:
    """The command renders a stage (`render_stage.py` with an argument, not only read or searched), other than a
    trial in `scratch/`."""
    return any(not re.search(r"(?:^|/)scratch/", stage)
               for stage in re.findall(r"render_stage\.py[\"']?[ \t]+([^\s|;&<>]+)", cmd))


def _shell_files(name: str, inp: Any) -> dict[str, str]:
    """The shell scripts (`*.sh`) a tool call writes, name to text: by Write, or in a shell command (`cat > x.sh <<E`)."""
    inp = inp if isinstance(inp, dict) else {}
    if name == "Write" and str(inp.get("file_path", "")).endswith(".sh"):
        return {Path(inp["file_path"]).name: str(inp.get("content", ""))}
    cmd = str(inp.get("command", "")) if name == "Bash" else ""
    return {Path(n).name: body for n, _, body in
            re.findall(r">\s*(\S+\.sh)\s*<<-?\s*['\"]?(\w+)['\"]?[^\n]*\n(.*?)\n\2\b", cmd, re.S)
            + [(n, tag, body) for tag, n, body in
               re.findall(r"<<-?\s*['\"]?(\w+)['\"]?\s*>\s*(\S+\.sh)[^\n]*\n(.*?)\n\1\b", cmd, re.S)]}


def _wrapped(cmd: str, texts: dict[str, str]) -> list[str]:
    """The texts of the shell scripts this command runs: by an interpreter (`bash run.sh`) or as a command (`./run.sh`,
    `scratch/run.sh`)."""
    return [x for n, x in texts.items() if re.search(
        rf"(?:\b(?:bash|sh|zsh|source)\s+(?:-\w+\s+)*(?:\S*/)?|(?:^|[(;&|]|\b(?:time|nohup))[ \t]*(?:[^\s;&|()<>]*/)?){re.escape(n)}(?![\w.])",
        cmd, re.M)]


def _with_wrappers(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The events, where a command that runs a shell script the agent wrote also holds that script's
    text: what it runs and renders then counts like a command typed directly."""
    texts: dict[str, str] = {}
    out = []
    for e in events:
        if e["kind"] == "write":
            texts.update(_shell_files("Write", {"file_path": e["path"], "content": e["content"]}))
        elif e["kind"] == "bash":
            ran = _wrapped(e["command"], texts)
            texts.update(_shell_files("Bash", {"command": e["command"]}))
            if ran:
                e = {**e, "command": "\n".join([e["command"], *ran])}
        out.append(e)
    return out


def rounds(events: list[dict[str, Any]], folder: Path) -> list[dict[str, Any]]:
    """The run's rounds, from the session's events: a round is a render of the scene and the images the agent looked
    at after it, with the script as it was then (rebuilt from its writes and edits), the output of the script's last
    run before it, and what the agent wrote until the next run. When the session critiques with a critic agent, a
    render the agent said was only a check of one fix ("no critique", in a message since the script's last run) is
    not a round: it joins the next round, or the last one when none follows,
    as one of its `checks`; so does a render of the same run looked at again after its critique. Any other render
    looked at with no critique stays a round of its own, a skipped one. With or without a critic agent, a render whose
    images were all in `scratch/` and had no critique is a trial: a check too, not a round."""
    script = f"{folder.name}.py"
    current = None
    last_run = ""
    said: list[str] = []          # what the agent wrote since the script's last run
    runs = 0
    out: list[dict[str, Any]] = []
    for e in _with_wrappers(events):
        k = e["kind"]
        if k == "write" and Path(e["path"]).name == script and folder.name in e["path"]:
            current = e["content"]
        elif k == "edit" and Path(e["path"]).name == script and folder.name in e["path"] and current is not None:
            current = current.replace(e["old"], e["new"]) if e["all"] else current.replace(e["old"], e["new"], 1)
        if k == "bash" and _is_script_run(e["command"], script):
            last_run = e.get("output", "")
            runs += 1
            said = []
            if out and not out[-1]["closed"]:
                out[-1]["closed"] = True
        if k == "bash" and _is_render(e["command"]) and folder.name in e["command"] + e.get("output", ""):
            if out and not out[-1]["images"] and not out[-1]["closed"]:
                out.pop()                                                   # a render nobody looked at
            out.append({"time": e["time"], "script": current, "run": last_run, "images": [], "texts": [],
                        "critics": [], "later": [], "closed": False, "lead": list(said), "trial": True,
                        "runs": runs})
        elif k == "look" and out and not out[-1]["closed"] and folder.name in e["path"]:
            judged = any(not c.get("answered") or c["answered"] <= (e["time"] or "") for c in out[-1]["critics"])
            if not re.search(r"(?:^|/)scratch/", e["path"]):
                out[-1]["trial"] = False
            out[-1]["later" if judged else "images"] += [(Path(e["path"]).stem, img)       # else: a critic still works
                                                         for img in e.get("images", [])]
        elif k == "text":
            said.append(e["text"])
            if out and out[-1]["images"] and not out[-1]["closed"]:
                out[-1]["texts"].append(e["text"])
        elif k == "agent" and out and not out[-1]["closed"] and re.search(r"critic|critiqu", e["agent"] + e["prompt"].lower()):
            out[-1]["critics"].append(e)
    out = [r for r in out if r["images"] or r["critics"]]
    for r in out:
        r["checks"] = [("after", im) for im in r["later"]]             # looked at once the critic had answered
    for r, nxt in zip(out, out[1:]):                # rendered again before its critique: one round
        if not r["critics"] and nxt["critics"] and r["runs"] == nxt["runs"]:
            nxt["images"], nxt["lead"], r["images"] = r["images"] + nxt["images"], r["lead"] + r["texts"], []
    out = [r for r in out if r["images"] or r["critics"]]
    critic = any(r["critics"] for r in out)
    merged: list[dict[str, Any]] = []
    waiting: list[tuple[str, Any]] = []
    for r in out:
        if r["critics"] or any(n == "Critique" for t in r["texts"] for n, _, _ in sections(t)):
            r["checks"] = waiting + r["checks"]
            waiting = []
            merged.append(r)
        elif not critic and not r["trial"]:
            r["checks"] = waiting + r["checks"]
            waiting = []
            merged.append(r)
        elif merged and merged[-1]["runs"] == r["runs"]:
            merged[-1]["checks"] += [("after", im) for im in r["images"]]   # the same run looked at again
        elif r["trial"] or any(re.search(r"\bno critique\b", t, re.I) for t in r["lead"] + r["texts"]):
            waiting += [("before", im) for im in r["images"]]      # a trial, or a check the agent announced
        else:
            r["checks"] = waiting + r["checks"]
            waiting = []
            merged.append(r)                                        # a skipped round
    if waiting and not merged:
        return out                                                  # nothing but trials: shown as they are
    if waiting:
        merged[-1]["checks"] += [("after", im) for _, im in waiting]
    return merged


def script_runs(folder: Path) -> list[dict[str, Any]]:
    """The scene script's runs, from `.scripts/runs.jsonl` (written by `show_logs(file=...)`): time, hash, and the
    text of that version (`.scripts/<hash>.py`)."""
    f = folder / ".scripts" / "runs.jsonl"
    out = []
    for line in (f.read_text().splitlines() if f.exists() else []):
        try:
            r = json.loads(line)
            r["text"] = (folder / ".scripts" / f"{r['hash']}.py").read_text()
        except (ValueError, KeyError, OSError):
            continue
        if r.get("script") == f"{folder.name}.py":
            out.append(r)
    return out


def _versions(rnds: list[dict[str, Any]], runs: list[dict[str, Any]]) -> None:
    """Each round's script: the version of the last run before its render, when the folder kept it."""
    for r in rnds:
        if r.get("time"):
            before = [x for x in runs if x["time"] <= _when(r["time"])]
            if before:
                r["script"] = before[-1]["text"]


def handback(text: str) -> str:
    """A subagent's answer without the frame Claude Code puts around it (a notice, then the answer indented)."""
    head, sep, body = text.partition("The report follows:")
    if not sep:
        return text.strip()
    import textwrap

    return textwrap.dedent(body.strip("\n")).strip()


def find_transcript(folder: Path) -> Path | None:
    """The Claude Code session file (or its subagent's) that made the scene. Claude Code gives each command it runs
    its session's id (CLAUDE_CODE_SESSION_ID): that session, when a call of it names the scene's script. Otherwise
    the newest session changed in the last two days that wrote `<folder>/<folder name>.py`, with the Write tool or
    from a shell command."""
    root = Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude")) / "projects"
    name = re.escape(f"{folder.name}.py")
    path = r"(?:[^\s'\"]*/)?"
    wrote = re.compile(rf'"file_path":\s*"{re.escape(str(folder))}/{name}"'
                       rf"|(?:>|\btee)\s*(?:\\?['\"])?{path}{name}"
                       rf"|open\(\\?['\"]{path}{name}\\?['\"],\s*\\?['\"]w")

    def newest(files: list[Path], made: Any) -> Path | None:
        found = []
        for f in files:
            try:
                with f.open(errors="ignore") as lines:
                    if made([x for x in lines if '"tool_use"' in x]):
                        found.append((f.stat().st_mtime, f))
            except OSError:
                continue
        return max(found)[1] if found else None

    current = os.environ.get("CLAUDE_CODE_SESSION_ID")
    if current and re.fullmatch(r"[\w-]+", current):
        def named(calls: list[str]) -> bool:
            return any(re.search(rf"(?<![\w-]){name}", x) for x in calls)
        f = newest(list(root.glob(f"*/{current}.jsonl")), named) or newest(
            list(root.glob(f"*/{current}/subagents/*.jsonl")), named)
        if f:
            return f
    since = time.time() - 2 * 86400
    recent = [f for f in [*root.glob("*/*.jsonl"), *root.glob("*/*/subagents/*.jsonl")] if f.stat().st_mtime > since]
    return newest(recent, lambda calls: any(wrote.search(x) for x in calls) and any(str(folder) in x for x in calls))


def placing_text(output: str) -> list[str]:
    """Each helper call's result, settle, check and the warnings, from a script run's printed output."""
    out = []
    for line in output.splitlines():
        line = line.strip()
        if re.search(rf"\b({'|'.join(HELPERS)}) on \S+: placed|\bsettle\b.*\(|\bcheck: \d|WARNING", line):
            if line not in out:
                out.append(line)
    return out


def verdict(critique: str) -> str | None:
    """`Overall: yes|partly|no` in a critique (None when missing or another word)."""
    m = re.search(r"overall\W{0,6}\s*(yes|partly|no)\b", critique, re.I)
    return m.group(1).lower() if m else None


def ended(events: list[dict[str, Any]]) -> bool:
    """Whether the session reached its end: the agent built the report, or its last word is a message."""
    return bool(events) and (events[-1]["kind"] == "text" or any(
        e["kind"] == "bash" and "generator_jukebox.report build" in e["command"] for e in events))


def unsaid(said: dict[str, list[str]], plans: list[str], bare_rounds: int, done: bool) -> list[str]:
    """What the agent should have written by now and did not: the plan (the script's docstring, or the Brief,
    Selection and Helpers sections), a critique for each round that has none (`bare_rounds`), Gaps and Obstacles
    once the run ended."""
    out = []
    if not plans and not (said.get("Brief") or said.get("Selection")):
        out.append("the plan (the script's docstring)")
    if bare_rounds:
        out.append(f"a critique for {bare_rounds} round(s)")
    out += [s for s in ("Gaps", "Obstacles") if done and not said.get(s)]
    return out


def plan(script: str | None) -> str:
    """A script's docstring: where an agent writes its plan (the element table, sizes, helpers, who decides what)."""
    import ast

    try:
        return (ast.get_docstring(ast.parse(script or "")) or "").strip()
    except SyntaxError:
        m = re.match(r'\s*(?:"""|\'\'\')(.*?)(?:"""|\'\'\')', script or "", re.S)
        return m.group(1).strip() if m else ""


def _diff(old: str | None, new: str | None, a: str, b: str) -> str:
    if not (old and new):
        return ""
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), a, b, n=2))


def _list(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{_inline(redact(x))}</li>" for x in items) + "</ul>"


def _fig(mime: str, data: str, alt: str) -> str:
    return (f'<figure><img alt="{html.escape(alt)}" src="data:{mime};base64,{data}">'
            f'<figcaption>{html.escape(alt)}</figcaption></figure>')


def _secs(x: float) -> str:
    m, s = divmod(int(round(x)), 60)
    return f"{m} min {s:02d} s" if m else f"{x:.1f} s"


def _phases(t: dict[str, Any], folder: Path) -> list[tuple[str, str]]:
    """When the run reached each step: the brief, the selection, the helpers, the first script run, each render,
    the end (from the session's times)."""
    marks: list[tuple[str, str]] = []
    said: set[str] = set()
    n = 0
    for e in _with_wrappers(t["events"]):
        if not e.get("time"):
            continue
        if e["kind"] == "text":
            for name, _, _ in sections(e["text"]):
                if name in ("Brief", "Selection", "Helpers") and name not in said:
                    said.add(name)
                    marks.append((name.lower(), e["time"]))
        elif e["kind"] == "bash" and _is_script_run(e["command"], f"{folder.name}.py") and "run" not in said:
            said.add("run")
            marks.append(("first script run", e["time"]))
            n += _is_render(e["command"])                      # rendered by the same command
        elif e["kind"] == "bash" and _is_render(e["command"]):
            n += 1
            marks.append((f"render {n}", e["time"]))
    return marks


def _time_md(t: dict[str, Any] | None, folder: Path, log: Path) -> str:
    lines = ["# Time", ""]
    if t and t["events"]:
        times = sorted(e["time"] for e in t["events"] if e.get("time"))
        marks = [("start", times[0])] + _phases(t, folder) + [("end", times[-1])]
        lines += ["| From | To | Time |", "|---|---|---|"]
        for (a, ta), (b, tb) in zip(marks, marks[1:]):
            x, y = _when(ta), _when(tb)
            idle = sum(max(0.0, min(y, w1) - max(x, w0)) for w0, w1 in t["waits"])
            lines.append(f"| {a} | {b} | {_secs(y - x - idle)} |")
        lines.append("")
        waited = sum(b - a for a, b in t["waits"])
        if waited:
            lines += [f"Not counted: {_secs(waited)} waiting for the user's next message.", ""]
    if t and t.get("tool_seconds"):
        tools = t["tools_busy"]
        lines += [f"Of {_secs(t['seconds'])} in all: tools {_secs(tools)}, the model about "
                  f"{_secs(max(0.0, t['seconds'] - tools))} (below, parallel calls each count in full).", "",
                  "| Tool time | Time | Share |", "|---|---|---|"]
        for k, v in sorted(t["tool_seconds"].items(), key=lambda kv: -kv[1]):
            lines.append(f"| {k} | {_secs(v)} | {100 * v / max(t['seconds'], 1):.0f}% |")
        lines.append("")
    steps = script_steps(log)
    if steps:
        lines += ["The scene script's last run: " + ", ".join(f"{k} {_secs(v)}" for k, v in steps) + ".", ""]
    if len(lines) == 2:
        lines.append("No times recorded.")
    return "\n".join(lines) + "\n"


def _cost_md(t: dict[str, Any] | None, svc: dict[str, Any]) -> str:
    lines = ["# Cost", ""]
    if t:
        lines += ["| Model | Requests | Input | Cache write | Cache read | Output |", "|---|---|---|---|---|---|"]
        for m, c in t["models"].items():
            lines.append(f"| {m} | {c.get('requests', 0)} | {c.get('input_tokens', 0):,} | "
                         f"{c.get('cache_creation_input_tokens', 0):,} | {c.get('cache_read_input_tokens', 0):,} | "
                         f"{c.get('output_tokens', 0):,} |")
        calls = ", ".join(f"{k} {v}" for k, v in sorted(t["tools"].items(), key=lambda kv: -kv[1]))
        lines += ["", f"Duration: {_secs(t['seconds'])}. Tool calls: {sum(t['tools'].values())} ({calls})."]
    else:
        lines.append("Models and tokens: unknown (no session transcript).")
    gens = svc.get("requests", {})
    if gens:
        lines += ["", f"Object requests to the service: {sum(gens.values())} ("
                  + ", ".join(f"`{g}` {n}" for g, n in sorted(gens.items())) + ")."]
    for s in svc.get("summary", []):
        lines.append(f"- {s}")
    if svc.get("server"):
        lines += ["", f"Service: {svc['server']}. Package: {__version__}."]
    return "\n".join(lines) + "\n"


def _seeds(folder: Path) -> list[dict[str, Any]]:
    """The scenes saved in the folder, oldest first: `name` (the seed, else the saved folder's name), `objects`,
    `file`, and `final` on the one the report attaches: the scene in the final picture, so the last one saved before
    it (a seed built afterwards to try the variations is not what was delivered). With no picture, or none saved
    before it, the newest, and `guess` is true. Trial scenes (`scratch/`) and the report's own copy are left out."""
    found = sorted((p for p in folder.glob("*/*.scene.json") if p.parent.name not in ("scratch", "report")),
                   key=lambda p: p.stat().st_mtime)
    picture = next((p for v in VIEWS if (p := folder / f"{folder.name}_{v}.png").exists()), None)
    before = [p for p in found if picture and p.stat().st_mtime <= picture.stat().st_mtime]
    out = []
    for sj in found:
        m = re.search(r"_s(\d+)$", sj.parent.name)
        try:
            count = len(json.loads(sj.read_text()).get("instances", []))
        except ValueError:
            count = None
        final = sj == (before or found)[-1]
        out.append({"name": m.group(1) if m else sj.parent.name, "objects": count, "file": sj, "final": final,
                    "guess": final and not before})
    return out


def _props(run: dict[str, Any], t: dict[str, Any] | None, svc: dict[str, Any], said: dict[str, list[str]],
           n_rounds: int, bare: int, overall: str | None, seeds: list[dict[str, Any]], plans: list[str],
           missing: list[str]) -> tuple[str, list[tuple[str, list[tuple[str, str]]]]]:
    """The page's side panel (HTML), and its rows by group (values in HTML) for the ticket's properties table."""
    fits: dict[str, int] = {}
    for sel in said.get("Selection", []) or plans[-1:]:
        for k, v in fit_summary(sel).items():
            fits[k] = fits.get(k, 0) + v
    fit = " ".join(f'<span class="chip fit-{k}">{v} {k}</span>' for k, v in sorted(
        fits.items(), key=lambda kv: (FITS + ("unrated",)).index(kv[0]))) or "not rated"
    rows = [("Status", '<span class="dot draft"></span>Draft, not sent'),
            ("Labels", '<span class=chip>generator-jukebox</span><span class=chip>jukebox-feedback</span>'),
            ("Scene", f"<code>{html.escape(run['scene'])}</code>"),
            ("Session", html.escape(str(run.get("session_id") or "unknown"))),
            ("Started", html.escape(run.get("started") or "?")),
            ("Rounds", f"{n_rounds}, {n_rounds - bare} with a critique" if bare else str(n_rounds)),
            ("Written", "all so far" if not missing else "missing: " + ", ".join(missing)),
            ("Fit", fit),
            ("Verdict", f'<span class="chip v-{overall}">{overall}</span>' if overall else "not given"),
            ("User rating", f'<span class="chip r-{run["rating"]}">{run["rating"]}</span>' if run.get("rating")
             else "not given")]
    if seeds:
        rows.append(("Seeds", ", ".join(
            f"{html.escape(x['name'])} ({'delivered, ' if x['final'] else ''}{x['objects']} objects)" for x in seeds)))
    side = ["".join(f'<div class=prop><span class=k>{k}</span><span class=v>{v}</span></div>' for k, v in rows)]
    run_rows = [("Package", f"generator-jukebox {html.escape(__version__)}")]
    if svc.get("server"):
        run_rows.append(("Service", html.escape(svc["server"])))
    if svc.get("check"):
        run_rows.append(("Check", html.escape(svc["check"][-1].replace("check: ", ""))))
    if svc.get("requests"):
        run_rows.append(("Requests", f"{sum(svc['requests'].values())} to the service"))
    if t:
        for m, c in t["models"].items():
            run_rows.append(("Model", f"{html.escape(m)}<br><span style='color:#8a8f98'>{c.get('requests', 0)} requests, "
                             f"{c.get('output_tokens', 0):,} out, {c.get('cache_read_input_tokens', 0):,} cache read</span>"))
        a = t.get("agent") or {}
        if a.get("kind"):
            run_rows.append(("Agent", "Claude Code session" if a["kind"] == "session"
                             else f"subagent of session {html.escape(str(t.get('session_id')))}"))
            run_rows.append(("Started in", html.escape(redact_paths(a.get("cwd", "?")))))
            check = skill_check(a)
            where = f" from {html.escape(redact_paths(a['skill_dir']))}" if a.get("skill_dir") else ""
            text = {"same": "same as the clone's SKILL.md", "differs": "differs from the clone's SKILL.md",
                    "not loaded": "not loaded"}[check]
            colour = "" if check == "same" else " style='color:#e5484d'"
            run_rows.append(("Skill", f"<span{colour}>{text}</span>{where}"))
        run_rows += [("Duration", _secs(t["seconds"])), ("Tool calls", str(sum(t["tools"].values())))]
    else:
        run_rows.append(("Tokens", "unknown"))
    side.append("<div class=side-h>Run</div>" + "".join(
        f'<div class=prop><span class=k>{k}</span><span class=v>{v}</span></div>' for k, v in run_rows))
    env = dict(run.get("environment") or {})
    ver = [(k.capitalize(), html.escape(str(env[k]))) for k in ("clone", "branch") if env.get(k)]
    ver += [(k, html.escape(str(env[k]))) for k in ("mujoco", "usd-core", "coacd", "bpy", "isaacsim") if env.get(k)]
    ver += [("Python", html.escape(env.get("python", "?"))), ("System", html.escape(env.get("system", "?")))]
    if t and t.get("harness"):
        ver.append(("Claude Code", html.escape(t["harness"])))
    side.append("<div class=side-h>Versions</div>" + "".join(
        f'<div class=prop><span class=k>{k}</span><span class=v>{v}</span></div>' for k, v in ver))
    return "".join(side), [("", rows), ("Run", run_rows), ("Versions", ver)]


def _plain(v: str) -> str:
    """A side-panel value as one line of text: tags dropped (chips and line breaks become separators)."""
    v = re.sub(r"<br\s*/?>|</span>\s*<span[^>]*>", " · ", v)
    v = html.unescape(re.sub(r"<[^>]+>", "", v))
    return re.sub(r"(\s*·\s*)+", " · ", v).strip(" ·").replace("|", "\\|")


def props_md(groups: list[tuple[str, list[tuple[str, str]]]]) -> str:
    """The side panel as a markdown table: the ticket's properties (the tracker has no free-form fields)."""
    out = ["| | |", "|---|---|"]
    for name, rows in groups:
        if name:
            out.append(f"| **{name}** | |")
        out += [f"| {k} | {_plain(v)} |" for k, v in rows if k not in ("Status", "Labels")]
    return "\n".join(out)


def build(scene: str | os.PathLike[str] | None = None, transcript: str | os.PathLike[str] | None = None,
          rating: str | None = None, note: str | None = None) -> Path:
    """Write the run's report, `report/index.html` (one self-contained page, images embedded) and
    `report/feedback.md`, redacted, from the scene folder `scene` (default: the working folder) and `transcript`
    (the Claude Code session file; default: the newest session that names the folder). From the session: the
    request, what the user said, the agent's sections (Brief, Selection, Helpers, Critique, Gaps, Obstacles), each
    round (the renders looked at, the critique, the script then and its changes, the placing), the failed calls, the
    docs read, time and cost. From the folder: the final renders, script, `.scene.json`, seeds and log. The user's
    verdict: `rating` ("good", "usable" or "poor") and `note`, kept in `report/run.json` for later builds. Returns
    the page's path."""
    folder = _dir(scene)
    rep = folder / REPORT
    rep.mkdir(exist_ok=True)
    if rating is not None and rating not in RATINGS:
        raise ValueError(f"rating must be one of {', '.join(RATINGS)}, not {rating!r}")
    old = json.loads((rep / "run.json").read_text()) if (rep / "run.json").exists() else {}
    tpath = Path(transcript) if transcript else find_transcript(folder)
    t = read_transcript(tpath) if tpath else None
    events = t["events"] if t else []
    times = sorted(e["time"] for e in events if e.get("time"))
    run = {"scene": folder.name, "prompt": t["prompt"] if t else old.get("prompt", ""),
           "session_id": t["session_id"] if t else old.get("session_id"), "package": __version__,
           "started": times[0] if times else old.get("started"), "environment": environment(),
           "rating": rating or old.get("rating"), "note": note or old.get("note")}
    if t and t["agent"].get("kind"):
        a = t["agent"]
        run["agent"] = {"kind": a["kind"], "started_in": redact_paths(a["cwd"]),
                        "skill_from": redact_paths(a.get("skill_dir", "")), "skill": skill_check(a)}
    said: dict[str, list[str]] = {}
    for e in events:
        if e["kind"] == "text":
            for name, title, body in sections(e["text"]):
                said.setdefault(name, []).append(f"### {title}\n\n{body}")
    rnds = rounds(events, folder)
    _versions(rnds, script_runs(folder))
    run["rounds"] = len(rnds)
    kept = {**run, "prompt": redact(run["prompt"]), "note": redact(run["note"]) if run.get("note") else run.get("note")}
    (rep / "run.json").write_text(json.dumps(kept, indent=2, ensure_ascii=False) + "\n")
    log = folder / f"{folder.name}.log.jsonl"
    svc = _service(log)
    seeds = _seeds(folder)
    def _crit(r: dict[str, Any]) -> list[str]:
        return [f"### {title}\n\n{b}" for txt in r["texts"] for name, title, b in sections(txt) if name == "Critique"]
    critiqued = any(r["critics"] or _crit(r) for r in rnds)         # then other messages are no verdict
    judged = [(n, "\n".join([c["output"] for c in r["critics"]] or _crit(r) or ([] if critiqued else r["texts"])))
              for n, r in enumerate(rnds, 1)]
    of, overall = next(((n, v) for n, text in reversed(judged) if (v := verdict(text))), (0, None))
    if not overall and said.get("Critique"):
        overall = verdict(said["Critique"][-1])
    elif overall and of < len(rnds):
        overall += f" (round {of})"                             # later rounds were not judged
    title = f"[jukebox feedback] {folder.name}: " + _headline(run["prompt"])

    body = [f"<h1>{html.escape(title)}</h1>",
            f"<div class=sub>Generation report · {len(rnds)} round(s) · built locally, not sent</div>"]
    md = [f"# {title}", "", f"Session `{run['session_id']}`, started {run['started']}, generator-jukebox "
          f"{__version__}, {len(rnds)} round(s).", ""]
    if not t:
        body.append("<div class=callout>No session transcript found: only the scene folder is reported.</div>")
        md += ["No session transcript found: only the scene folder is reported.", ""]
    final_script = folder / f"{folder.name}.py"
    plans = [plan(r["script"]) for r in rnds] + [plan(final_script.read_text()) if final_script.exists() else ""]
    plans = [x for i, x in enumerate(plans) if x and x not in plans[:i]]
    bare = sum(1 for r in rnds if not r["critics"] and not _crit(r))
    missing = unsaid(said, plans, bare, ended(events))
    if t and missing:
        body.append("<div class=callout>The agent did not write: " + ", ".join(missing) + ".</div>")
        md += ["The agent did not write: " + ", ".join(missing) + ".", ""]
    user_md = redact((rep / "user.md").read_text()) if (rep / "user.md").exists() else ""
    if run.get("rating") or run.get("note") or user_md:
        parts = [f"<b>The user's verdict: {html.escape(run.get('rating') or 'not rated')}.</b>"]
        if run.get("note"):
            parts.append(_inline(redact(run["note"])))
        body.append("<div class=user>" + " ".join(parts) + (md_html(user_md) if user_md else "") + "</div>")
        md += ["> [!NOTE]", f"> **The user's verdict: {run.get('rating') or 'not rated'}.** "
               + redact(run.get("note") or ""), ""] + ([user_md, ""] if user_md else [])
    prompt = redact(run["prompt"])
    body += ["<h2>Request</h2>", f"<blockquote>{_inline(prompt).replace(chr(10), '<br>')}</blockquote>"]
    md += ["# Request", "", "> " + prompt.replace("\n", "\n> "), ""]
    given = [(m, d) for e in events if e["kind"] == "input" for m, d in e["images"]]
    seen: set[str] = set()
    for e in events:                     # a picture named by its path in the request, as the agent opened it
        if e["kind"] == "look" and e["path"] in run["prompt"] and e["path"] not in seen and e.get("images"):
            seen.add(e["path"])
            given += list(e["images"])
    if given:
        (rep / "inputs").mkdir(exist_ok=True)
        for i, (m, d) in enumerate(given):
            ext = "jpg" if "jpeg" in m else "png"
            (rep / "inputs" / f"{i}.{ext}").write_bytes(base64.b64decode(d))
            body.append(_fig(m, d, "image given with the request"))
            md += [f"![image given with the request](inputs/{i}.{ext})", ""]
    if t and t.get("user_messages"):
        body += ["<h3>What the user said during the run</h3>", _list(t["user_messages"])]
        md += ["## What the user said during the run", ""] + [f"- {redact(x)}" for x in t["user_messages"]] + [""]
    for name in ("Brief", "Selection", "Helpers"):
        for text in said.get(name, []):
            body.append(md_html(redact(text)))
            md += [redact(text), ""]
    if plans:
        body += ["<h2>The agent's plan</h2>", "<p class=small>The script's docstring"
                 + (", as it ended" if len(plans) > 1 else "") + ".</p>", md_html(redact(plans[-1]))]
        md += ["# The agent's plan", "", "The script's docstring" + (", as it ended." if len(plans) > 1 else "."), "",
               redact(plans[-1]), ""]
        if len(plans) > 1:
            body.append(_fold("The first plan", redact(plans[0])))
            md += ["+++ The first plan", "", redact(plans[0]), "", "+++", ""]
    (rep / "rounds").mkdir(exist_ok=True)
    prev = None
    for n, r in enumerate(rnds, 1):
        body.append(f"<details class=section open><summary>Round {n}</summary><div>")
        md += [f"# Round {n}", ""]
        for i, (view, (mime, data)) in enumerate(r["images"]):
            body.append(_fig(mime, data, f"round {n}, {view}"))
            ext = "jpg" if "jpeg" in mime else "png"
            (rep / "rounds" / f"{n}_{i}_{view}.{ext}").write_bytes(base64.b64decode(data))
            md += [f"![round {n}, {view}](rounds/{n}_{i}_{view}.{ext})", ""]
        if r["checks"]:
            figs = []
            for j, (when, (view, (mime, data))) in enumerate(r["checks"]):
                figs.append(_fig(mime, data, f"check {when} the critique, {view}"))
                ext = "jpg" if "jpeg" in mime else "png"
                (rep / "rounds" / f"{n}_check{j}_{view}.{ext}").write_bytes(base64.b64decode(data))
                md += [f"![round {n}, check {when} the critique, {view}](rounds/{n}_check{j}_{view}.{ext})", ""]
            body.append(f"<details><summary>Working checks in this round ({len(figs)} image(s) looked at without "
                        f"the critic)</summary>{''.join(figs)}</details>")
        for c in r["critics"]:
            who = c["agent"] + (f", {c['model']}" if c.get("model") else "")
            text = redact(handback(c["output"])) or ("(its answer was not found in the session)" if c.get("elsewhere")
                                                    else "(no answer)")
            body.append(f"<h4>The critic ({html.escape(who)})</h4>" + md_html(re.sub(r"^#+ Critique\s*\n", "", text)))
            md += [f"#### The critic ({who})", "", text, ""]
        crit = _crit(r)
        words = crit or [x for x in (_without(x, ("Gaps", "Obstacles")) for x in r["texts"]) if x]   # those: in Final
        if words:
            label = "" if crit else "<h4>What the agent wrote after looking</h4>"
            body.append(label + "".join(md_html(redact(x)) for x in words))
            md += ([] if crit else ["#### What the agent wrote after looking", ""]) + [redact(x) for x in words] + [""]
        elif not r["critics"]:
            body.append("<div class=callout>No critique written for this round.</div>")
        happened = placing_text(r["run"])
        if happened:
            body += [f"<h4>Placing and check, round {n}</h4>", _list(happened)]
            md += [f"#### Placing and check, round {n}", ""] + [f"- {redact(x)}" for x in happened] + [""]
        change = _diff(prev, r["script"], f"round {n - 1}", f"round {n}")
        if change:
            body.append(_fold(f"Changes from round {n - 1}", redact(change)))
            md += [f"+++ Changes from round {n - 1}", "", "```diff", redact(change), "```", "", "+++", ""]
        if r["script"]:
            body.append(_fold(f"Script, round {n}", redact(r["script"])))
        if r["script"] and not change:        # the ticket: the final script once, each round as its changes
            if prev and prev == r["script"]:
                md += [f"*Script, round {n}: unchanged.*", ""]
            elif final_script.exists():
                md += [f"*Script, round {n}: the final script below, with the later changes undone.*", ""]
            else:
                md += [f"+++ Script, round {n}", "", "```python", redact(r["script"]), "```", "", "+++", ""]
        prev = r["script"] or prev
        body.append("</div></details>")
    body.append("<h2>Final</h2>")
    md += ["# Final", ""]
    for view in VIEWS[:2]:
        png = folder / f"{folder.name}_{view}.png"
        if png.exists():
            body.append(_img(png, f"final, {view}"))
            md += [f"![final, {view}]({png.name})", ""]
    happened = placing(log) or svc.get("check", []) + svc.get("removed", [])
    if happened:
        body += ["<h4>Placing and check</h4>", _list(happened)]
        md += ["#### Placing and check", ""] + [f"- {redact(x)}" for x in happened] + [""]
    if seeds:
        rows = "".join(f"<tr><td>{html.escape(x['name'])}</td><td>{x['objects']}</td><td>{'delivered' if x['final'] else ''}</td></tr>"
                       for x in seeds)
        body.append(f"<h4>Seeds saved</h4><table><tr><th>Seed</th><th>Objects in the scene</th><th></th></tr>{rows}</table>")
        md += ["#### Seeds saved", ""] + [f"- {x['name']}: {x['objects']} objects{', delivered' if x['final'] else ''}" for x in seeds] + [""]
    for name in ("Gaps", "Obstacles"):
        for text in said.get(name, []):
            body.append(md_html(redact(text)))
            md += [redact(text), ""]
    if t and t.get("failures"):
        body += [f"<h4>Failed calls ({len(t['failures'])})</h4>",
                 _list([f"`{x['call']}` → {x['error']}" for x in t["failures"]])]
        md += [f"#### Failed calls ({len(t['failures'])})", ""] + [f"- `{redact(x['call'])}` → {redact(x['error'])}"
                                                                   for x in t["failures"]] + [""]
    if t and t.get("docs"):
        body += ["<h4>Docs and examples read</h4>", _list([f"`{d}`" for d in t["docs"]])]
        md += ["#### Docs and examples read", ""] + [f"- `{d}`" for d in t["docs"]] + [""]
    if svc.get("objects"):
        rows = "".join(f"<tr><td><code>{html.escape(str(o['slug']))}</code></td><td>{html.escape(str(o['format']))}</td>"
                       f"<td>{o['seed'] if o['seed'] is not None else ''}</td><td><code>{html.escape(str(o['hash']))}</code></td>"
                       f"<td><code>{html.escape(str(o['request_id'] or 'not given'))}</code></td></tr>" for o in svc["objects"])
        body.append(f"<details><summary>Service requests ({len(svc['objects'])} objects)</summary><table><tr><th>Generator"
                    f"</th><th>Format</th><th>Seed</th><th>Hash</th><th>Request id</th></tr>{rows}</table></details>")
        md += ["+++ Service requests", "", "| Generator | Format | Seed | Hash | Request id |", "|---|---|---|---|---|"] + [
            f"| `{o['slug']}` | {o['format']} | {o['seed'] if o['seed'] is not None else ''} | `{o['hash']}` | "
            f"`{o['request_id'] or 'not given'}` |" for o in svc["objects"]] + ["", "+++", ""]
    if final_script.exists():
        last = next((r["script"] for r in reversed(rnds) if r["script"]), None)
        change = _diff(last, final_script.read_text(), "last round", "final") if last else ""
        if change:
            md += ["+++ Changes from the last round to the final script", "", "```diff", redact(change), "```", "", "+++", ""]
        body.append(_fold("Final script", redact(final_script.read_text())))
        md += ["+++ Final script", "", "```python", redact(final_script.read_text()), "```", "", "+++", ""]
    for old in rep.glob("*.scene.json"):                                   # an earlier report's: the scene may differ
        old.unlink()
    final = next((x for x in seeds if x["final"]), None)
    if final:
        sj = final["file"]
        body.append(_fold(f"scene.json ({sj.parent.name})", redact_paths(sj.read_text())))
        (rep / sj.name).write_text(redact(redact_paths(sj.read_text())))   # attached to the ticket
        note = f"The `.scene.json` is attached. It is `{sj.parent.name}`" + (
            ", the newest: no scene in the folder was saved before the final picture, so it may not be the one shown."
            if final["guess"] else ", the last scene saved before the final picture.")
        body.append(md_html(note))
        md += [note, ""]
    else:
        body.append("<div class=callout>No scene saved: no <code>*/*.scene.json</code> in the folder (the run "
                    "stopped before <code>save()</code>).</div>")
        md += ["No scene saved: no `*/*.scene.json` in the folder (the run stopped before `save()`).", ""]
    for part in (_time_md(t, folder, log), _cost_md(t, svc)):
        body.append(md_html(part))
        md += [part, ""]
    if t:
        steps = "".join(f'<p class="step {s["kind"]}">{html.escape(s["kind"])}: {html.escape(redact(s["text"]))}</p>'
                        for s in t["steps"])
        body.append(f"<details class=section><summary>Steps, in order ({len(t['steps'])})</summary><div>{steps}</div></details>")
        steps_md = [f"+++ Steps, in order ({len(t['steps'])})", ""] + [
            f"- **{s['kind']}**: " + _short(redact(s["text"]), STEP_CHARS).replace("\n", " ") for s in t["steps"]] + ["", "+++", ""]

    side, groups = _props(run, t, svc, said, len(rnds), bare, overall, seeds, plans, missing)
    top = (f"<div class=top><span>Physicl</span><span class=sep>›</span><span>Jukebox feedback</span>"
           f"<span class=sep>›</span><b>{html.escape(folder.name)}</b></div>")
    page = (f"<!DOCTYPE html><html><head><meta charset=utf-8><meta name=viewport content='width=device-width'>"
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>{top}<div class=wrap><main>"
            f"<div class=inner>" + "\n".join(body) + f"</div></main><aside>{side}</aside></div></body></html>\n")
    (rep / "index.html").write_text(page)
    (rep / "feedback.md").write_text("\n".join(md))
    # The tracker's ticket that replaces the page (send()): the same content, the side panel as a properties table.
    (rep / "ticket.md").write_text("\n".join([md[0], "", props_md(groups), ""] + md[1:] + (steps_md if t else [])))
    return rep / "index.html"


def redact_paths(text: str) -> str:
    """Home paths and emails only (the scene's hashes and ids stay)."""
    text = text.replace(str(Path.home()), "~")
    return _RULES[3][0].sub(_RULES[3][1], text)



# -- command line ------------------------------------------------------------------------------------------------
_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
          ".json": "application/json", ".txt": "text/plain", ".md": "text/markdown"}
_IMG = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")


# The service's limits: over one, it refuses the report and no
# ticket is created, so a report is fitted to them before it is sent. Raising one here needs the service deployed first.
STEP_CHARS = 160                # a step in the ticket: its start only (the page has them whole)
TICKET_CHARS = 240_000          # the tracker: 250,000 for a description, counting an emoji as two (the service: 400,000)
MAX_FILES = 60
MAX_FILE_BYTES = 40 * 1024 * 1024
MAX_NOTE = 2000


def _fit(text: str, limit: int = TICKET_CHARS) -> str:
    """The ticket's text within `limit` characters: its folded parts left out one by one, the least useful first
    (steps, then the rounds' scripts and changes from the first round, the service requests, the plan, the final
    script); then cut. Each says it was left out."""
    for title in (r"Steps, in order", r"Script, round \d+", r"Changes from round \d+", r"Service requests",
                  r"The first plan", r"Final script"):
        while len(text) > limit:
            m = re.search(rf"^\+\+\+ ({title}[^\n]*)\n.*?^\+\+\+$\n?", text, re.S | re.M)
            if not m:
                break
            text = f"{text[:m.start()]}*{m.group(1)}: left out, too long for a ticket.*\n{text[m.end():]}"
    end = "\n\n*Cut here: too long for a ticket.*\n"
    return text if len(text) <= limit else text[:limit - len(end)] + end


def _fit_files(text: str, files: list[tuple[str, Path]]) -> tuple[str, list[tuple[str, Path]]]:
    """The report's files the service takes, and the text saying which were left out: a file empty or over
    MAX_FILE_BYTES, then, over MAX_FILES, the rounds' renders from the first round (the request's pictures, the final
    renders and the `.scene.json` last)."""
    why = {n: "empty or over 40 MB" for n, f in files if not 0 < f.stat().st_size <= MAX_FILE_BYTES}
    kept = [n for n, _ in files if n not in why]

    def order(n: str) -> tuple[int, int]:
        m = re.match(r"rounds/(\d+)_", n)
        return (0, int(m.group(1))) if m else (2 if n.endswith(".json") else 1, 0)

    why.update({n: "too many files" for n in sorted(kept, key=order)[:max(0, len(kept) - MAX_FILES)]})
    text = _IMG.sub(lambda m: f"*{m.group(1)}: left out of the ticket, {why[m.group(2)]}.*" if m.group(2) in why
                    else m.group(0), text)
    for n in why:
        if n.endswith(".json"):
            text += f"\n*{n}: left out of the ticket, {why[n]}.*\n"
    return text, [(n, f) for n, f in files if n not in why]


def _fit_note(note: str) -> str:
    """The note within MAX_NOTE characters, as the service counts them (UTF-16)."""
    raw = note.encode("utf-16-le")
    return note if len(raw) <= 2 * MAX_NOTE else raw[:2 * (MAX_NOTE - 1)].decode("utf-16-le", "ignore") + "…"


def send(client: Any, scene: str | os.PathLike[str] | None = None, transcript: str | os.PathLike[str] | None = None,
         rating: str | None = None, note: str | None = None) -> dict[str, str]:
    """Build the run's report and file it as a ticket in Physicl's tracker, through the Physicl API (which holds the
    tracker's token):
    the ticket has the page's content (`report/ticket.md`: the side panel as a properties table, the sections, every
    render), the renders uploaded to the tracker, the `.scene.json` attached. Returns {"id"}, the report ID."""
    build(scene, transcript, rating, note)
    rep = _dir(scene) / REPORT
    text = (rep / "ticket.md").read_text()
    def local(link: str) -> Path | None:          # an image link of the report: under report/, or the scene folder
        if link.startswith(("http://", "https://")):
            return None
        return next((p for p in (rep / link, rep.parent / link) if p.is_file()), None)

    images = list(dict.fromkeys(m.group(2) for m in _IMG.finditer(text)))
    missing = [n for n in images if not n.startswith(("http://", "https://")) and local(n) is None]
    if missing:
        raise FileNotFoundError(f"report images not found under {rep} or {rep.parent}: {', '.join(missing)}")
    attach = sorted(p.name for p in rep.glob("*.scene.json"))
    files = [(n, local(n)) for n in images if local(n)] + [(n, rep / n) for n in attach]
    for n, f in files:
        if f.suffix.lower() not in _TYPES:
            raise ValueError(f"report file of an unexpected type: {n}")
    try:
        text, files = _fit_files(text, files)
        links = _upload(client, files)
        text = _IMG.sub(lambda m: f"![{m.group(1)}]({links.get(m.group(2), m.group(2))})", text)
        fitted = _fit(text)
        if fitted != text:                        # shortened: the whole text goes with it, as a file
            (rep / FULL).write_text(text)
            links.update(_upload(client, [(FULL, rep / FULL)]))
            attach.append(FULL)
            head, _, rest = text.partition("\n")
            fitted = _fit(f"{head}\n\n*Too long for a ticket: the whole report is attached ({FULL}).*\n{rest}")
        run = json.loads((rep / "run.json").read_text()) if (rep / "run.json").exists() else {}
        body = {"feedback": fitted, "meta": {"sdkVersion": __version__},
                "attachments": [{"name": n, "assetUrl": links[n]} for n in attach if n in links]}
        if rating or run.get("rating"):
            body["rating"] = rating or run.get("rating")
        if note or run.get("note"):
            body["note"] = _fit_note(redact(note or run.get("note")))
        out = client._request("POST", "/reports", body=body)
    except Exception as e:
        _mark_sent(rep, f"Sending failed: {type(e).__name__}: {e}", "failed")
        raise
    _mark_sent(rep, f"Sent: report {out.get('id', '')}", "sent")
    return out


FULL = "full_report.md"


def _upload(client: Any, files: list[tuple[str, Path]]) -> dict[str, str]:
    """Each file straight to the tracker's storage, with the headers it asked for (no Physicl key: another host).
    Returns name to its asset URL."""
    import urllib.request

    links: dict[str, str] = {}
    if not files:
        return links
    ups = client._request("POST", "/reports/uploads", body={"files": [
        {"name": n, "contentType": _TYPES[f.suffix.lower()], "size": f.stat().st_size} for n, f in files]})["uploads"]
    for (n, f), u in zip(files, ups):
        req = urllib.request.Request(u["uploadUrl"], data=f.read_bytes(), method="PUT", headers={
            "content-type": _TYPES[f.suffix.lower()], "cache-control": "public, max-age=31536000",
            **{h["key"]: h["value"] for h in u.get("headers", [])}})
        with urllib.request.urlopen(req, timeout=client.timeout) as r:
            r.read()
        links[n] = u["assetUrl"]
    return links


def _mark_sent(rep: Path, status: str, kind: str) -> None:
    """The local page says what became of the sending: sent (with the report ID) or failed (with the error)."""
    status = redact(status)
    page = rep / "index.html"
    if not page.exists():
        return
    text = page.read_text()
    text = text.replace('<span class="dot draft"></span>Draft, not sent',
                        f'<span class="dot {kind}"></span>{html.escape(status)}')
    text = text.replace("built locally, not sent", html.escape(status))
    page.write_text(text)
    (rep / "sent.json").write_text(json.dumps({"status": kind, "text": status,
                                               "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m generator_jukebox.report", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write report/index.html from the scene folder and the session")
    b.add_argument("--scene", help="the scene folder (default: the working folder)")
    b.add_argument("--transcript", help="the Claude Code session file (default: the newest that names the folder)")
    b.add_argument("--rating", choices=RATINGS, help="the user's verdict on the scene")
    b.add_argument("--note", help="the user's comment")
    a = ap.parse_args(argv)
    try:
        print(build(a.scene, a.transcript, a.rating, a.note))
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
