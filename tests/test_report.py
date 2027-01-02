"""A run's report, built at the end from a fake scene folder and a fake Claude Code session; nothing is sent."""
import base64
import json
import os
import re
from pathlib import Path

import pytest

from generator_jukebox import report

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16
B64 = base64.b64encode(PNG).decode()
FAKE_TOKEN = "Zk3" + "q9" * 25          # token-shaped, never a real one


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    f = tmp_path / "box_scene"
    f.mkdir()
    (f / "box_scene.py").write_text('"""An open box of books.\n\n| Element | Generator |\n|---|---|\n| box | cardboard-box |\n"""\n'
                                    "# round 2\nscene.fill(box, books, rotations='flat')\n")
    for v in ("3q", "top", "front"):
        (f / f"box_scene_{v}.png").write_bytes(PNG)
    (f / "box_scene_s42").mkdir()
    (f / "box_scene_s42" / "box_scene.scene.json").write_text(json.dumps({"instances": [1, 2, 3]}))
    lines = [
        {"level": "INFO", "time": "2026-12-11T10:00:00.000", "message": "connected to https://api.example/v1/jukebox: parametric-jukebox 1.2 (build 9), 300 generators"},
        {"level": "DEBUG", "message": "POST /objects/decor%2Fobjects%2Fclosed-book/instances ok in 80 ms"},
        {"level": "INFO", "time": "2026-12-11T10:00:04.000", "message": "service: 3 objects (0 reused from storage), 6 files downloaded (2.0 MB), 0 retries, 3s"},
        {"level": "DEBUG", "message": "object decor/objects/closed-book (glb): hash h9, request req-77", "event": "instance",
         "slug": "decor/objects/closed-book", "format": "glb", "hash": "h9", "seed": 4, "request_id": "req-77"},
        {"level": "INFO", "logger": "generator_jukebox.place", "time": "2026-12-11T10:00:06.000", "message": "fill on box: placed 3"},
        {"level": "INFO", "time": "2026-12-11T10:00:09.000", "message": "check: 3 passed, 0 failed"},
    ]
    (f / "box_scene.log.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return f


def _a(rid, when, *content, model="claude-opus-5-5"):
    return {"type": "assistant", "requestId": rid, "timestamp": when, "cwd": "/x/clone",
            "message": {"model": model, "usage": {"input_tokens": 10, "output_tokens": 50}, "content": list(content)}}


def _u(when, *content, **kw):
    return {"type": "user", "timestamp": when, "cwd": "/x/clone", "sessionId": "sess-123", "version": "2.9.0",
            "message": {"role": "user", "content": list(content) if len(content) != 1 or not isinstance(content[0], str)
                        else content[0]}, **kw}


def _call(i, name, **inp):
    return {"type": "tool_use", "id": i, "name": name, "input": inp}


def _res(i, content, **kw):
    return {"type": "tool_result", "tool_use_id": i, "content": content, **kw}


def _transcript(tmp_path: Path, folder: Path) -> Path:
    home, script = str(Path.home()), str(folder / "box_scene.py")
    render = f"cd {folder} && python render_stage.py box_scene_s42/box_scene.usda box_scene eevee"
    look = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": B64}}]
    rows = [
        _u("2026-12-11T10:00:00Z", "An open box with books"),
        _a("r1", "2026-12-11T10:00:05Z", {"type": "text", "text": "### Brief\n\nOne open box, 6 books.\n\n### Selection\n\n"
           "| Element | Generator | Fit |\n|---|---|---|\n| box | cardboard-box | good |\n| books | closed-book | stand-in: no paperback |"},
           _call("t1", "Bash", command=f"cat {home}/proj/.env; export API_KEY={FAKE_TOKEN}")),
        _u("2026-12-11T10:00:06Z", _res("t1", "mail me at someone@example.com")),
        _a("r2", "2026-12-11T10:00:10Z", {"type": "text", "text": "### Helpers\n\n#### box\n1. fill, flat: books lie on their face"},
           _call("t2", "Write", file_path=script, content="# round 1\nscene.fill(box, books)\n"),
           _call("t3", "Bash", command=f"cd {folder} && python box_scene.py")),
        _u("2026-12-11T10:00:30Z", _res("t2", "ok"), _res("t3", "fill on box: placed 6, skipped 0\ncheck: 6 passed, 0 failed")),
        _a("r3", "2026-12-11T10:00:40Z", _call("t4", "Bash", command=render), _call("t5", "Read", file_path=str(folder / "box_scene_3q.png"))),
        _u("2026-12-11T10:00:50Z", _res("t4", "wrote box_scene_3q.png"), _res("t5", look)),
        _a("r4", "2026-12-11T10:01:00Z", {"type": "text", "text": "### Critique, round 1\n\n- books stand up\n\nOverall: partly. Decision: iterate."},
           _call("t6", "Edit", file_path=script, old_string="# round 1\nscene.fill(box, books)",
                 new_string="# round 2\nscene.fill(box, books, rotations='flat')"),
           _call("t7", "Bash", command=f"cd {folder} && python box_scene.py")),
        _u("2026-12-11T10:01:10Z", _res("t6", "ok"), _res("t7", "fill on box: placed 3, skipped 3")),
        _u("2026-12-11T10:01:12Z", "lay the books flat please"),
        _a("r5", "2026-12-11T10:01:20Z", _call("t8", "Bash", command=render), _call("t9", "Read", file_path=str(folder / "box_scene_top.png")),
           _call("t10", "Read", file_path="/clone/docs/helpers.md")),
        _u("2026-12-11T10:01:30Z", _res("t8", "ok"), _res("t9", look), _res("t10", "File does not exist.", is_error=True)),
        _a("r5b", "2026-12-11T10:01:40Z", _call("t11", "Agent", subagent_type="jukebox-critic", prompt="the request, renders")),
        _u("2026-12-11T10:01:50Z", _res("t11", [{"type": "text", "text": "[Subagent hand-back] Model output. The report follows:\n  ### Critique\n  \n  1. a book leans on the wall\n  \n  Overall: yes: it reads as a box of books"}])),
        _a("r6", "2026-12-11T10:02:00Z", {"type": "text", "text": "### Critique, round 2\n\nOverall: yes\n\n### Gaps\n\n- no paperback\n\n"
                                                                "### Obstacles\n\n- docs path wrong, 10 s"}),
    ]
    f = tmp_path / "sess-123.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (tmp_path / "sess-123" / "subagents").mkdir(parents=True)
    (tmp_path / "sess-123" / "subagents" / "agent-a.jsonl").write_text(json.dumps(
        _a("s1", "2026-12-11T10:01:30Z", model="claude-sonnet-5-5")) + "\n")
    return f


def test_the_report_is_built_from_the_session_and_the_folder(folder, tmp_path):
    session = _transcript(tmp_path, folder)
    page = report.build(folder, session, rating="good", note="Nice, at someone@example.com")
    html = page.read_text()
    md = (folder / "report" / "feedback.md").read_text()
    run = json.loads((folder / "report" / "run.json").read_text())
    assert run["prompt"] == "An open box with books" and run["session_id"] == "sess-123" and run["rounds"] == 2
    assert run["rating"] == "good" and run["agent"]["kind"] == "session"
    for text in ("One open box, 6 books.", "fill, flat", "books stand up", "no paperback", "docs path wrong",
                 "Round 1</summary>", "Round 2</summary>", "The critic (jukebox-critic)", "a book leans on the wall", "Changes from round 1", "fill on box: placed 6, skipped 0",
                 "lay the books flat please", "Failed calls (1)", "docs/helpers.md", "claude-sonnet-5-5",
                 "1 good</span>", "1 stand-in</span>", "Service requests (1 objects)", "req-77", 'class="chip v-yes"', "Seeds", "verdict: good"):
        assert text in html, text
    assert "Subagent hand-back" not in md and "did not write" not in html and "The agent's plan</h2>" in html and "cardboard-box</td>" in html
    assert len(list((folder / "report" / "rounds").glob("*.png"))) == 2 and "rounds/1_0_box_scene_3q.png" in md
    for leak in (str(Path.home()), "someone@example.com", FAKE_TOKEN, "/proj/.env"):
        assert leak not in html and leak not in md, leak
    report.build(folder, session)                                         # a later build keeps the user's verdict
    assert json.loads((folder / "report" / "run.json").read_text())["rating"] == "good"


def test_without_a_session_the_folder_alone_is_reported(folder, monkeypatch, tmp_path):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "none"))
    html = report.build(folder).read_text()
    assert "No session transcript found" in html and "did not write" not in html and "Tokens" in html and "fill on box: placed 3" in html


def test_the_session_is_found_by_the_script_it_wrote(folder, monkeypatch, tmp_path):
    proj = tmp_path / "cfg" / "projects" / "-x-clone"
    proj.mkdir(parents=True)
    f = _transcript(proj, folder)
    (proj / "other.jsonl").write_text(json.dumps(_u("2026-12-11T09:00:00Z", f"look at {folder}")) + "\n")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "cfg"))
    assert report.find_transcript(folder) == f


def test_each_round_shows_the_version_that_ran(folder, tmp_path):
    from generator_jukebox import logs

    session = _transcript(tmp_path, folder)
    script = folder / "box_scene.py"
    keep = folder / ".scripts"
    first = "# edited in the shell, round 1\nscene.fill(box, books)\n"
    script.write_text(first)
    logs.keep_script(str(folder), str(script))
    runs = (keep / "runs.jsonl").read_text().splitlines()
    assert len(runs) == 1 and len(list(keep.glob("*.py"))) == 1
    row = json.loads(runs[0])
    row["time"] = report._when("2026-12-11T10:00:20Z")                 # before the first render
    (keep / "runs.jsonl").write_text(json.dumps(row) + "\n")
    html = report.build(folder, session).read_text()
    assert "edited in the shell, round 1" in html


def test_only_what_is_due_is_missing():
    plan_only, crit = {}, {"Critique": ["x"]}
    assert report.unsaid(plan_only, ["| a | good |"], 0, False) == []
    assert report.unsaid(plan_only, [], 0, False) == ["the plan (the script's docstring)"]
    assert report.unsaid(plan_only, ["p"], 2, False) == ["a critique for 2 round(s)"]
    assert report.unsaid(crit, ["p"], 0, True) == ["Gaps", "Obstacles"]
    assert report.fit_summary("| Element | Fit |\n|---|---|\n| fridge | good |\n| milk | stand-in, no gable |") == \
        {"good": 1, "stand-in": 1}
    assert report.ended([{"kind": "bash", "command": "python -m generator_jukebox.report build"}])
    assert not report.ended([{"kind": "bash", "command": "python scene.py"}])


def test_with_a_critic_a_round_ends_at_its_answer(tmp_path):
    folder = tmp_path / "desk"
    folder.mkdir()
    def look(t, view):
        return {"kind": "look", "time": t, "path": str(folder / f"desk_{view}.png"), "images": [(view, ("image/png", "AA=="))]}
    def render(t):
        return {"kind": "bash", "time": t, "command": f"python render_stage.py desk_s1/desk_s1.usda {folder}/desk eevee", "output": ""}
    def run(t):
        return {"kind": "bash", "time": t, "command": "python desk.py", "output": ""}
    def critic(t):
        return {"kind": "agent", "time": t, "agent": "jukebox-critic", "model": None, "prompt": "", "output": "Overall: partly"}
    events = [run("1"), render("2"), look("3", "3q"), critic("4"),
              run("5"), {"kind": "text", "time": "5b", "text": "Checking the fix, no critique."},
              render("6"), look("7", "top"),                                 # a check the agent announced
              run("8"), render("9"), look("10", "3q"), critic("11"),
              render("12"), look("13", "3q")]                                # the final picture, after the last critic
    rnds = report.rounds(events, folder)
    assert len(rnds) == 2 and all(r["critics"] for r in rnds)
    assert [w for w, _ in rnds[1]["checks"]] == ["before", "after"]
    unannounced = [e for e in events if e.get("text") != "Checking the fix, no critique."]
    rnds = report.rounds(unannounced, folder)                          # the same render, not announced: skipped
    assert len(rnds) == 3 and not rnds[1]["critics"]


def test_a_general_purpose_subagent_given_the_critic_file_is_the_critic(tmp_path):
    """When the clone was made after the session started, jukebox-critic is not loaded: the agent runs the critic's
    instructions in a general-purpose subagent, whose prompt says "critique", not "critic"."""
    folder = tmp_path / "tote"
    folder.mkdir()
    events = [{"kind": "bash", "time": "1", "command": "python tote.py", "output": ""},
              {"kind": "bash", "time": "2", "command": f"python render_stage.py tote_s1/tote_s1.usda {folder}/tote eevee", "output": ""},
              {"kind": "look", "time": "3", "path": str(folder / "tote_3q.png"), "images": [("3q", ("image/png", "AA=="))]},
              {"kind": "agent", "time": "4", "agent": "general-purpose", "model": None,
               "prompt": "You critique a simulated scene from its pictures only.", "output": "Overall: partly"}]
    rnds = report.rounds(events, folder)
    assert len(rnds) == 1 and rnds[0]["critics"]


def test_bold_lines_count_as_headings():
    said = report.sections("Done.\n\n**Gaps**\n- no egg helper\n\n**Obstacles**\n- bins too shallow\n\n**Next**\nrerun")
    assert [(n, b) for n, _, b in said] == [("Gaps", "- no egg helper"), ("Obstacles", "- bins too shallow")]
    said = report.sections("**Stand-ins and gaps**\n- no mouse\n\n**Obstacles** (about 10 minutes in all)\n- slow render")
    assert [(n, b) for n, _, b in said] == [("Gaps", "- no mouse"), ("Obstacles", "- slow render")]


def test_sections_and_verdicts():
    text = "intro\n## Brief\nA\n### detail\nB\n## Selection\n| Element | Fit |\n|---|---|\n| a | poor: too small |\n"
    got = {name: body for name, _, body in report.sections(text)}
    assert "B" in got["Brief"] and report.fit_summary(got["Selection"]) == {"poor": 1}
    assert report.plan('"""Plan.\n\n| a | b |"""\nx = 1\n').startswith("Plan.") and report.plan("x = (") == ""
    assert report.verdict("**Overall:** partly, the door is empty") == "partly" and report.verdict("fine") is None


def test_the_agent_and_the_skill_it_followed_are_read(tmp_path):
    skill = (Path(report.__file__).resolve().parents[2] / ".claude/skills/jukebox-scene/SKILL.md").read_text()
    body = skill.split("\n---\n", 1)[1].strip()
    base = "Base directory for this skill: /x/generator-jukebox/.claude/skills/jukebox-scene\n\n"

    def agent(name, sidechain, text):
        lines = [{"type": "user", "isSidechain": sidechain, "cwd": "/x/dev", "sessionId": "s1", "version": "2.1",
                  "message": {"role": "user", "content": "a fridge"}},
                 {"type": "user", "isMeta": True, "isSidechain": sidechain, "cwd": "/x/dev", "sessionId": "s1",
                  "message": {"role": "user", "content": [{"type": "text", "text": base + text}]}}]
        p = tmp_path / name
        p.write_text("\n".join(json.dumps(x) for x in lines))
        return report.read_transcript(p)["agent"]

    same = agent("a.jsonl", False, body)
    assert same["kind"] == "session" and same["cwd"] == "/x/dev" and report.skill_check(same) == "same"
    old = agent("b.jsonl", True, "# An older skill\n")
    assert old["kind"] == "subagent" and report.skill_check(old) == "differs"
    assert report.skill_check({"kind": "session", "cwd": "/x"}) == "not loaded"


def test_nothing_private_reaches_any_report_file(folder, tmp_path):
    home = str(Path.home())
    jwt = "eyJ" + "a" * 20 + "." + "b" * 20 + "." + "c" * 20
    leaks = (home, "someone@example.com", FAKE_TOKEN, jwt, "sk-" + "x" * 24, "/proj/.env")
    secret = f"{home}/proj/.env someone@example.com token={FAKE_TOKEN} {jwt} sk-{'x' * 24}"
    script = str(folder / "box_scene.py")
    (folder / "box_scene.log.jsonl").write_text(json.dumps({"level": "INFO", "message": f"fill on box: placed 3 {secret}"}) + "\n")
    rows = [
        _u("2026-12-11T10:00:00Z", f"An open box with books. {secret}"),
        _a("r1", "2026-12-11T10:00:05Z", {"type": "text", "text": f"### Brief\n\n{secret}"},
           _call("t1", "Write", file_path=script, content=f"# {secret}\nscene.fill(box, books)\n"),
           _call("t2", "Bash", command=f"cd {folder} && python box_scene.py")),
        _u("2026-12-11T10:00:30Z", _res("t1", "ok"), _res("t2", f"fill on box: placed 6 {secret}", is_error=True)),
        _a("r2", "2026-12-11T10:00:40Z", _call("t3", "Read", file_path=str(folder / "box_scene_3q.png"))),
        _u("2026-12-11T10:00:50Z", _res("t3", [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": B64}}])),
        _a("r3", "2026-12-11T10:01:00Z", {"type": "text", "text": f"### Critique, round 1\n\n- {secret}\n\nOverall: yes\n\n### Gaps\n\n- {secret}"}),
        _u("2026-12-11T10:01:10Z", f"one more thing: {secret}"),
    ]
    session = tmp_path / "sess-p.jsonl"
    session.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    report.build(folder, session, rating="good", note=secret)
    files = [p for p in (folder / "report").rglob("*") if p.is_file() and p.suffix in (".html", ".md", ".json")]
    assert {p.name for p in files} >= {"index.html", "feedback.md", "run.json"}
    for p in files:
        text = p.read_text()
        for leak in leaks:
            assert leak not in text, (p.name, leak)


def test_the_pictures_given_with_the_request_are_kept(folder, tmp_path):
    ref = tmp_path / "refs" / "packing.jpeg"
    jpeg = base64.b64encode(b"\xff\xd8\xff\xe0" + b"\0" * 16).decode()
    pasted = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": B64}}
    seen = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg}}]
    render = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": B64}}]
    rows = [
        _u("2026-12-11T10:00:00Z", {"type": "text", "text": f"A packing station. Reference picture: {ref}"}, pasted),
        _a("r1", "2026-12-11T10:00:05Z", _call("t1", "Read", file_path=str(ref))),
        _u("2026-12-11T10:00:06Z", _res("t1", seen)),
        _a("r2", "2026-12-11T10:00:10Z", _call("t2", "Read", file_path=str(ref))),          # opened twice, kept once
        _u("2026-12-11T10:00:11Z", _res("t2", seen)),
        _a("r3", "2026-12-11T10:00:40Z", _call("t3", "Read", file_path=str(folder / "box_scene_3q.png"))),
        _u("2026-12-11T10:00:50Z", _res("t3", render)),                                      # a render, not given
        _a("r4", "2026-12-11T10:01:00Z", {"type": "text", "text": "### Critique, round 1\n\n- fine\n\nOverall: yes"}),
    ]
    session = tmp_path / "sess-i.jsonl"
    session.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    html = report.build(folder, session).read_text()
    md = (folder / "report" / "feedback.md").read_text()
    inputs = sorted(p.name for p in (folder / "report" / "inputs").iterdir())
    assert inputs == ["0.png", "1.jpg"]
    assert (folder / "report" / "inputs" / "1.jpg").read_bytes() == base64.b64decode(jpeg)
    assert html.count('alt="image given with the request"') == 2
    assert "](inputs/0.png)" in md and "](inputs/1.jpg)" in md


def test_report_becomes_a_linear_ticket_with_the_page_content(folder, tmp_path, monkeypatch):
    """Client.report(): the page's content (properties, sections, renders, steps) in one ticket; renders and the
    .scene.json uploaded straight to the tracker's storage (no Physicl key there), their links put in the text."""
    import urllib.request

    from generator_jukebox import Client

    session = _transcript(tmp_path, folder)
    sent, puts = [], []

    def fake_request(self, method, path, *, body=None, **kw):
        sent.append((method, path, body))
        if path == "/reports/uploads":
            return {"uploads": [{"name": f["name"], "uploadUrl": f"https://storage.example/{i}?sig=x",
                                 "assetUrl": f"https://uploads.tracker.invalid/ws/{i}", "headers": [{"key": "x-meta", "value": "1"}]}
                                for i, f in enumerate(body["files"])]}
        return {"id": "issue-1"}

    class Done:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b""

    def fake_urlopen(req, timeout=None):
        puts.append(req)
        return Done()

    monkeypatch.setattr(Client, "_request", fake_request)
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    out = Client(api_key="k" * 40, base_url="https://api.example/v1/jukebox").report(folder, rating="usable", transcript=session)
    assert out == {"id": "issue-1"}
    (_, _, up), (_, path, ticket) = [x for x in sent if x[1] != "/version"]   # the client says hello first
    names = [f["name"] for f in up["files"]]
    assert path == "/reports" and "box_scene.scene.json" in names and any(n.startswith("rounds/") for n in names)
    assert all(f["contentType"] in ("image/png", "application/json") for f in up["files"])
    assert len(puts) == len(names) and all(p.full_url.startswith("https://storage.example/") for p in puts)
    assert all("Authorization" not in p.headers and "X-api-key" not in p.headers and p.headers["X-meta"] == "1" for p in puts)
    text = ticket["feedback"]
    assert text.startswith("# [jukebox feedback] box_scene")
    for part in ("| Scene | box_scene |", "| **Run** | |", "| **Versions** | |", "# Request", "Round 1", "+++ Steps, in order",
                 "The `.scene.json` is attached."):
        assert part in text, part
    links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    assert links and all(x.startswith("https://uploads.tracker.invalid/ws/") for x in links)   # every render a tracker link
    assert "box_scene_3q.png" in names                    # the final renders too (they sit in the scene folder)
    assert ticket["attachments"] == [{"name": "box_scene.scene.json",
                                      "assetUrl": f"https://uploads.tracker.invalid/ws/{names.index('box_scene.scene.json')}"}]
    assert ticket["rating"] == "usable" and ticket["meta"]["sdkVersion"]


def test_the_wait_for_the_user_is_not_in_the_duration(folder, tmp_path):
    rows = [_u("2026-12-11T10:00:00Z", "An open box with books"),
            _a("r1", "2026-12-11T10:01:00Z", {"type": "text", "text": "Done. How does it look?"}),
            _u("2026-12-11T11:01:00Z", "good"),
            _a("r2", "2026-12-11T11:01:30Z", {"type": "text", "text": "Sent."})]
    f = tmp_path / "s.jsonl"
    f.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    t = report.read_transcript(f)
    assert t["seconds"] == 90
    md = report._time_md(t, folder, folder / "none.jsonl")
    assert "| start | end | 30.0 s |" in md and "Not counted: 60 min 00 s" in md


def test_a_message_sent_while_a_tool_runs_is_not_a_wait(tmp_path):
    rows = [_u("2026-12-11T10:00:00Z", "An open box"), _a("r1", "2026-12-11T10:00:10Z", _call("t1", "Bash", command="sleep")),
            _u("2026-12-11T10:05:00Z", "status"), _u("2026-12-11T10:06:00Z", _res("t1", "ok"))]
    f = tmp_path / "s.jsonl"
    f.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    assert report.read_transcript(f)["seconds"] == 360


@pytest.mark.parametrize("again", ["bash run.sh", "(time bash run.sh) 2>&1 | tail", "./run.sh 2", "python edit.py && bash run.sh"])
def test_runs_through_the_agents_own_shell_script_are_rounds(tmp_path, again):
    folder = tmp_path / "sink"
    folder.mkdir()
    wrapper = "P=/env/bin/python\n$P sink.py $1\n$P render_stage.py sink_s1/sink_s1.usda sink eevee"
    def bash(t, cmd):
        return {"kind": "bash", "time": t, "command": cmd, "output": ""}
    def look(t):
        return {"kind": "look", "time": t, "path": str(folder / "sink_3q.png"), "images": [("image/png", "AA==")]}
    def critic(t):
        return {"kind": "agent", "time": t, "agent": "jukebox-critic", "model": None, "prompt": "", "output": "Overall: partly"}
    events = [bash("0", "grep -n camera render_stage.py | head"),
              bash("1", f"cat > run.sh <<'E'\n{wrapper}\nE\nbash run.sh"), look("2"), critic("3"),
              bash("4", again), look("5"), critic("6"), bash("7", again), look("8")]
    rnds = report.rounds(events, folder)
    assert [len(r["critics"]) for r in rnds] == [1, 1, 0]


def test_the_title_is_what_was_asked_for():
    h = report._headline
    assert h("An open box with books") == "An open box with books"
    assert h("Build this mini-scene with generator-jukebox and save it: a full sink. Name the scene sink.") == "a full sink"
    assert h("A shelf 1.2 m high: three boxes") == "A shelf 1.2 m high: three boxes"
    long = h("a " + "very " * 40 + "long shelf")
    assert len(long) <= 100 and long.endswith("very…")


def test_gaps_and_obstacles_are_left_to_the_final_part():
    text = "Done.\n\n### Gaps\n- no lid\n\n#### detail\nx\n\n### Next\nrerun\n\n**Obstacles**\n- slow"
    assert report._without(text, ("Gaps", "Obstacles")) == "Done.\n\n### Next\nrerun"


@pytest.mark.parametrize("command", ["cat > box_scene.py <<'E'\nscene\nE\npython box_scene.py",
                                     "python - <<'E'\nopen('box_scene.py','w').write(s)\nE"])
def test_a_script_written_from_the_shell_is_found(folder, monkeypatch, tmp_path, command):
    proj = tmp_path / "cfg" / "projects" / "-x-clone"
    proj.mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
    def session(name, cmd):
        f = proj / f"{name}.jsonl"
        f.write_text(json.dumps(_a("r1", "2026-12-11T10:00:00Z", _call("t1", "Bash", command=cmd))) + "\n")
        return f
    made = session("made", f"cd {folder}; {command}")
    session("reader", f"cat {folder}/box_scene.py | head")                       # newer, only reads it
    assert report.find_transcript(folder) == made
    session("elsewhere", f"cd /other/box_scene; {command}")                      # same name, another folder
    assert report.find_transcript(folder) == made


def test_the_current_session_is_used_first(folder, monkeypatch, tmp_path):
    proj = tmp_path / "cfg" / "projects" / "-x-clone"
    proj.mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "cfg"))
    rows = lambda cmd: json.dumps(_a("r1", "2026-12-11T10:00:00Z", _call("t1", "Bash", command=cmd))) + "\n"
    (proj / "now.jsonl").write_text(rows("python box_scene.py 3"))
    (proj / "before.jsonl").write_text(rows(f"cat > {folder}/box_scene.py <<'E'\nE"))
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "now")
    assert report.find_transcript(folder) == proj / "now.jsonl"
    (proj / "now.jsonl").write_text(rows("ls"))                                  # this session has nothing to do with it
    assert report.find_transcript(folder) == proj / "before.jsonl"


def test_a_long_request_with_its_setup_gets_the_scene_as_title():
    h = report._headline
    long = ("Build this scene with generator-jukebox and save it: one busy kitchen aisle, with everything open. Name it k.\n\n"
            "The aisle is 5 m long, and so on, over many lines.\n\n"
            "The service and its key are in the environment (PHYSICL_API_URL).\n\nNobody will answer.")
    assert h(long) == "one busy kitchen aisle, with everything open"
    assert h("The clone is in /x/y.\n\nA shelf with three boxes") == "A shelf with three boxes"
    assert h("A second version of the kitchen in /Users/x/scenes/kitchen, with tools") == \
        "A second version of the kitchen in kitchen, with tools"


def test_rounds_with_scripts_in_scratch_and_a_second_render_before_the_critique(tmp_path):
    folder = tmp_path / "aisle"
    folder.mkdir()
    def bash(t, cmd):
        return {"kind": "bash", "time": t, "command": cmd, "output": ""}
    def look(t, name="aisle_3q"):
        return {"kind": "look", "time": t, "path": str(folder / f"{name}.png"), "images": [("image/png", "AA==")]}
    def critic(t):
        return {"kind": "agent", "time": t, "agent": "jukebox-critic", "model": None, "prompt": "", "output": "Overall: partly"}
    render = ("cat > scratch/render_all.sh <<'E'\nagain() { \"$@\"; }\nS=aisle_s1/aisle_s1.usda\n"
              "again $PY tools/render_stage.py $S aisle cycles\nE\ntime scratch/render_all.sh")
    events = [bash("0", "(time python aisle.py 1) > scratch/run1.txt"), bash("1", render), look("2"), critic("3"),
              bash("4", "cat > scratch/run.sh <<'E'\npython aisle.py 1\nE\nchmod +x scratch/run.sh; (scratch/run.sh &) ; sleep 9"),
              bash("5", "time scratch/render_all.sh 2>/dev/null"), look("6"), bash("7", "scratch/render_all.sh std"), critic("8"),
              bash("9", f"cd {folder}; python render_stage.py scratch/t_floor.usda scratch/t_floor eevee"), look("10", "t_floor_3q"),
              bash("11", f"{folder}/scratch/run.sh"), bash("12", "scratch/render_all.sh"), look("13")]
    rnds = report.rounds(events, folder)
    assert [(len(r["images"]), len(r["critics"]), len(r["checks"])) for r in rnds] == [(1, 1, 0), (1, 1, 1), (1, 0, 0)]


@pytest.mark.parametrize("critic", [True, False])
def test_a_trial_looked_at_in_scratch_is_a_check_not_a_round(tmp_path, critic):
    folder = tmp_path / "table"
    def build(t, where="table"):
        return {"kind": "bash", "time": t, "output": "",
                "command": f"python table.py 1 && python render_stage.py table_s1/table_s1.usda {where} eevee"}
    def look(t, name):
        return {"kind": "look", "time": t, "path": str(folder / f"{name}.png"), "images": [("image/png", "AA==")]}
    def judged(t):
        return [{"kind": "agent", "time": t, "agent": "jukebox-critic", "model": None, "prompt": "", "output": "Overall: yes"}] \
            if critic else [{"kind": "text", "time": t, "text": "### Critique, round 1\n\nOverall: yes"}]
    trial = [build("0", "scratch/trial"), look("1", "scratch/trial_3q")]
    first = [build("2"), look("3", "table_3q"), *judged("4")]
    other = [build("5", "scratch/seed7"), look("6", "scratch/seed7_top")]
    skipped = [build("7"), look("8", "table_top")]
    def counted(events):
        return [([n for n, _ in r["images"]], [(w, im[0]) for w, im in r["checks"]]) for r in report.rounds(events, folder)]
    before, after = ("before", "trial_3q"), ("after", "seed7_top")
    assert counted(trial + first + other) == [(["table_3q"], [before, after])]
    assert counted(trial + first + other + skipped) == [(["table_3q"], [before]), (["table_top"], [("before", "seed7_top")])]
    assert [n for n, _ in counted(trial)] == [["trial_3q"]]                      # nothing else to show: kept


def test_a_build_is_named_as_one_however_it_is_started():
    run, both, render = "running the scene script", "running the scene script, then rendering", "rendering"
    sh = {"run.sh": "P=python\n$P aisle.py $1 > scratch/run.out\n$P ../clone/tools/render_stage.py aisle_s1/aisle_s1.usda $2 eevee"}
    def kind(cmd):
        return report._tool_kind("Bash", {"command": cmd}, sh)
    assert kind("cd scenes/aisle && $PY aisle.py 1 2>&1 | tail -5; cat scratch/run1.txt") == run
    assert kind("python - <<'E'\np='aisle.py'\nE\nP=.venv/bin/python; time $P aisle.py 1 > scratch/run1.out") == run
    assert kind("cd scratch && python ../aisle.py 5 | tail") == run                              # the scene, tried from scratch/
    assert kind("(time ./run.sh 1 aisle) > scratch/last.txt 2>&1") == kind("python aisle.py && python render_stage.py a.usda a") == both
    assert kind('while pgrep -f "aisle.py 2" >/dev/null; do sleep 3; done; grep KEPT scratch/run2.out') == run       # waits for it
    assert kind("while pgrep -f 'run.sh 1 aisle' >/dev/null; do sleep 3; done; head scratch/last.txt") == both
    assert kind("python render_closeups.py a.usda a") == kind("$PY tools/render_stage.py scratch/t.usda scratch/t") == render
    assert kind("cat > scratch/d.py <<'E'\npc.describe('x')\nE\npython scratch/d.py") == "catalogue and size checks"
    assert kind("cd scenes/aisle/scratch && python desc.py; ls scratch/") == "catalogue and size checks"
    assert kind("sed -n 1,80p tools/render_stage.py") == kind("grep -n fill aisle.py") == "reading docs and code"
    assert kind("sleep 240; cat scratch/last.txt") == "waiting (sleep)"


def test_each_step_of_the_script_gets_its_own_time(tmp_path):
    rows = [(0, "connected to x"), (5, "fill on drawer middle: placed 57, skipped 7"), (20, "stack on worktop left: placed 9"),
            (28, "stack on worktop left: placed 7"), (33, "slots on dishwasher: placed 11"), (40, "settle (mujoco): 17% (0.34 s)"),
            (43, "settle (mujoco): 80% (1.6 s)"), (50, "bump test (mujoco): 15%"), (55, "check: 11 passed"), (56, "save: x.usda")]
    log = tmp_path / "a.log.jsonl"
    log.write_text("".join(json.dumps({"time": f"2026-12-16T12:00:{t:02}.000", "level": "INFO", "message": m}) + "\n" for t, m in rows))
    assert report.script_steps(log) == [("connect", 0), ("fill on drawer middle", 5), ("stack on worktop left x2", 23),
                                        ("slots on dishwasher", 5), ("settle", 10), ("check", 12), ("save", 1), ("total", 56)]


def test_a_ticket_too_long_loses_its_least_useful_folds_first():
    fold = lambda t, n: f"+++ {t}\n\n```\n" + "x" * n + "\n```\n\n+++\n"
    text = "# Title\n" + fold("Script, round 1", 500) + fold("Changes from round 1", 500) + fold("Final script", 500) + fold("Steps, in order (9)", 500)
    out = report._fit(text, 1300)
    assert "Final script\n\n```" in out and "Changes from round 1\n\n```" in out and "Script, round 1: left out" in out and "Steps, in order (9): left out" in out
    assert len(out) <= 1300 and report._fit(text, 5000) == text and len(report._fit("y" * 9000, 1000)) == 1000


def test_a_cut_never_leaves_half_a_home_path(tmp_path):
    home = str(Path.home())
    for n in range(60, 90):
        assert home[:-1] not in report._short("a" * 60 + " " + home + "/dev/scene", n)


def test_claude_codes_own_summary_is_not_the_users_words(tmp_path):
    rows = [_u("2026-12-11T10:00:00Z", "An open box"), _a("r1", "2026-12-11T10:00:10Z", {"type": "text", "text": "ok"}),
            _u("2026-12-11T10:05:00Z", "This session is being continued", isCompactSummary=True)]
    f = tmp_path / "s.jsonl"
    f.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    t = report.read_transcript(f)
    assert t["user_messages"] == [] and t["waits"] == []


def test_the_request_given_with_the_skills_command_is_kept(tmp_path):
    def command(name, args):
        return f"<command-message>{name}</command-message>\n<command-name>/{name}</command-name>\n<command-args>{args}</command-args>"

    rows = [_u("2026-12-11T09:59:00Z", command("model", "opus")),
            _u("2026-12-11T10:00:00Z", command("jukebox-scene", "Build a box\n\nwith <b>books</b>")),
            _a("r1", "2026-12-11T10:00:10Z", {"type": "text", "text": "How does it look?"}),
            _u("2026-12-11T10:05:00Z", "good")]
    f = tmp_path / "s.jsonl"
    f.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    t = report.read_transcript(f)
    assert t["prompt"] == "Build a box\n\nwith <b>books</b>" and t["user_messages"] == ["good"]


def test_the_scene_in_the_final_picture_is_attached_not_the_newest(folder, monkeypatch, tmp_path):
    """Seed 42 was delivered, then seed 43 built to try a variation; trials in scratch/, an earlier report's copy."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "none"))

    def saved(where, name, when, objects):
        (folder / where).mkdir(exist_ok=True)
        f = folder / where / f"{name}.scene.json"
        f.write_text(json.dumps({"instances": [0] * objects}))
        os.utime(f, (when, when))

    (folder / "box_scene_s42" / "box_scene.scene.json").unlink()
    saved("box_scene_s42", "box_scene_s42", 1000, 3)
    for v in ("3q", "top", "front"):
        os.utime(folder / f"box_scene_{v}.png", (2000, 2000))
    saved("box_scene_s43", "box_scene_s43", 3000, 5)
    saved("scratch", "layout", 1500, 1)
    saved("report", "box_scene_s43", 4000, 5)
    report.build(folder)
    rep = folder / "report"
    assert [p.name for p in rep.glob("*.scene.json")] == ["box_scene_s42.scene.json"]           # the old copy is gone
    md, ticket = (rep / "feedback.md").read_text(), (rep / "ticket.md").read_text()
    assert "It is `box_scene_s42`, the last scene saved before the final picture." in md
    assert "- 42: 3 objects, delivered\n- 43: 5 objects\n" in md
    assert "| Seeds | 42 (delivered, 3 objects), 43 (5 objects) |" in ticket                   # no trial, no copy

    for v in ("3q", "top", "front"):
        (folder / f"box_scene_{v}.png").unlink()                                                # nothing to compare with
    saved("by_hand", "box", 2500, 2)
    report.build(folder)
    assert [p.name for p in rep.glob("*.scene.json")] == ["box_scene_s43.scene.json"]
    md = (rep / "feedback.md").read_text()
    assert "so it may not be the one shown" in md and "- by_hand: 2 objects" in md


def _background(tmp_path, folder, name, notices=(), own=None, result=None):
    """A session of one round whose critic, call "d1", ran in the background as agent abc1: launched at 10:01:30, the
    render looked at again at 10:01:50, then `notices` (session lines); `own`: the last line of the agent's own file;
    `result`: what the call returned, when not the launch."""
    look = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": B64}}]
    render = f"cd {folder} && python render_stage.py box_scene_s42/box_scene.usda box_scene eevee"
    png = str(folder / "box_scene_3q.png")
    rows = [_u("2026-12-11T10:00:00Z", "A box"),
            _a("r1", "2026-12-11T10:01:00Z", _call("a1", "Bash", command=f"cd {folder} && python box_scene.py"),
               _call("b1", "Bash", command=render)),
            _u("2026-12-11T10:01:20Z", _res("a1", "ok"), _res("b1", "ok")),
            _a("r2", "2026-12-11T10:01:29Z", _call("d1", "Agent", subagent_type="jukebox-critic", prompt="look")),
            _u("2026-12-11T10:01:30Z", _res("d1", [{"type": "text", "text": result or
               "Async agent launched successfully. (internal metadata)\nagentId: abc1 (internal ID)\noutput_file: /x"}])),
            _a("r3", "2026-12-11T10:01:50Z", _call("c1", "Read", file_path=png)),
            _u("2026-12-11T10:01:51Z", _res("c1", look)), *notices]
    f = tmp_path / f"{name}.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    if own:
        (tmp_path / name / "subagents").mkdir(parents=True)
        (tmp_path / name / "subagents" / "agent-abc1.jsonl").write_text(json.dumps(own) + "\n")
    report.build(folder, transcript=f)
    md = (folder / "report" / "feedback.md").read_text()
    assert "Async agent launched" not in md                  # (the page's log of every call has it: what the call returned)
    return f, md, (folder / "report" / "ticket.md").read_text()


def _finished(call, answer):
    return (f"<task-notification>\n<task-id>x</task-id>\n<tool-use-id>{call}</tool-use-id>\n<status>completed</status>\n"
            f"<result>{answer}</result>\n</task-notification>")


def test_a_critic_run_in_the_background_is_read_from_its_notice(folder, tmp_path):
    mine = _finished("d1", "### Critique\n\n1. a book leans on the wall\n\nOverall: partly: one book")
    f, md, ticket = _background(tmp_path, folder, "notice", [
        {"type": "queue-operation", "timestamp": "2026-12-11T10:02:10Z", "content": _finished("other", "not the critic")},
        {"type": "queue-operation", "timestamp": "2026-12-11T10:02:10Z", "content": mine},            # the same one,
        {"type": "attachment", "timestamp": "2026-12-11T10:02:11Z", "attachment": {"type": "queued_command", "prompt": mine}}])
    assert md.count("a book leans on the wall") == 1 and "not the critic" not in md              # said twice, shown once
    assert "| Verdict | partly |" in ticket
    t = report.read_transcript(f)
    (round_,) = report.rounds(t["events"], folder)
    assert len(round_["images"]) == 1 and not round_["checks"]                  # looked at before the critic answered
    assert t["tool_seconds"][report._tool_kind("Agent", {})] == 41                                # launched to answered


SENT = ("  This agent's report was delivered to you as a message from \"abc1\" (its SubagentHandback call). Read it there; "
        "it is not repeated here.\n  \nagentId: abc1 (use SendMessage)")


def test_a_critique_sent_as_a_message_is_read_from_the_message(folder, tmp_path):
    """Claude Code may give the critic's answer as a message, before the call returns, and only say so in its result."""
    text = ("<agent-message from=\"abc1\">\n[Subagent hand-back] Model output. The report follows:\n  ### Critique\n  \n"
            "  1. the bowl is half empty\n  \n  Overall: yes: a table with fruit\n</agent-message>")
    line = {"type": "queue-operation", "timestamp": "2026-12-11T10:01:29Z", "content": text}
    _, md, ticket = _background(tmp_path, folder, "sent", [line, line], result=SENT)
    assert md.count("the bowl is half empty") == 1 and "delivered to you" not in md and "agent-message" not in md
    assert "Subagent hand-back" not in md and "| Verdict | yes |" in ticket


def test_a_critique_sent_as_a_message_is_read_from_the_critics_file_when_the_session_lost_it(folder, tmp_path):
    own = _a("s1", "2026-12-11T10:01:28Z", _call("h", "SubagentHandback", message="1. the lid floats\n\nOverall: no"))
    _, md, ticket = _background(tmp_path, folder, "lost", own=own, result=SENT)
    assert "the lid floats" in md and "| Verdict | no |" in ticket
    pointer = _finished("d1", SENT)                                  # in the background, and its notice only points to it
    _, md, _ = _background(tmp_path, folder, "both", [{"type": "queue-operation", "timestamp": "2026-12-11T10:02:10Z",
                                                       "content": pointer}], own=own)
    assert "the lid floats" in md and "delivered to you" not in md


def test_a_background_critic_without_a_notice_is_read_from_its_own_file(folder, tmp_path):
    answer = _a("s1", "2026-12-11T10:02:10Z", {"type": "text", "text": "1. the lid floats\n\nOverall: no"})
    _, md, ticket = _background(tmp_path, folder, "own", own=answer)
    assert "the lid floats" in md and "| Verdict | no |" in ticket


def test_a_background_critic_that_never_answered_is_said(folder, tmp_path):
    working = _a("s1", "2026-12-11T10:02:10Z", {"type": "text", "text": "Opening the first render"}, _call("z", "Read", file_path="a.png"))
    _, md, _ = _background(tmp_path, folder, "none", own=working)
    assert "its answer was not found in the session" in md and "Opening the first render" not in md


def test_the_verdict_is_the_critics_not_a_message_quoting_it(folder, tmp_path):
    look = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": B64}}]
    render = f"cd {folder} && python render_stage.py box_scene_s42/box_scene.usda box_scene eevee"
    def rnd(i, m, *more):
        return [_a(f"r{i}", f"2026-12-11T10:{m:02}:00Z", _call(f"a{i}", "Bash", command=f"cd {folder} && python box_scene.py"),
                   _call(f"b{i}", "Bash", command=render), _call(f"c{i}", "Read", file_path=str(folder / "box_scene_3q.png")), *more),
                _u(f"2026-12-11T10:{m:02}:30Z", _res(f"a{i}", "ok"), _res(f"b{i}", "ok"), _res(f"c{i}", look),
                   *([_res(f"d{i}", "Overall: partly: the floor is upright")] if more else []))]
    rows = [_u("2026-12-11T10:00:00Z", "A box"), *rnd(1, 1, _call("d1", "Agent", subagent_type="jukebox-critic", prompt="look")), *rnd(2, 5),
            _a("r9", "2026-12-11T10:09:00Z", {"type": "text", "text": "Fixed. The critic's last word was Overall: no."})]
    f = tmp_path / "s.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    report.build(folder, transcript=f)
    assert "| Verdict | partly (round 1) |" in (folder / "report" / "ticket.md").read_text()


def test_files_over_the_services_limits_are_left_out_and_said(tmp_path, monkeypatch):
    def f(name, size=3):
        p = tmp_path / name.replace("/", "_")
        p.write_bytes(b"x" * size)
        return name, p
    files = [f("inputs/0.png"), *[f(f"rounds/{n}_0_v.png") for n in (10, 2, 1)], f("a_3q.png"), f("a.scene.json")]
    text = "".join(f"![{n}]({n})\n" for n, _ in files if not n.endswith(".json"))
    assert report._fit_files(text, files) == (text, files)
    monkeypatch.setattr(report, "MAX_FILES", 4)
    out, kept = report._fit_files(text, files)
    assert [n for n, _ in kept] == ["inputs/0.png", "rounds/10_0_v.png", "a_3q.png", "a.scene.json"]    # 1 and 2 go first
    assert "*rounds/1_0_v.png: left out of the ticket, too many files.*" in out and "![a_3q.png](a_3q.png)" in out
    monkeypatch.setattr(report, "MAX_FILE_BYTES", 10)
    out, kept = report._fit_files(text, [*files[:-1], f("a.scene.json", 11)])
    assert "a.scene.json" not in [n for n, _ in kept] and "*a.scene.json: left out of the ticket, empty or over 40 MB.*" in out


def test_a_long_note_is_cut_as_the_service_counts():
    assert report._fit_note("fine") == "fine" and report._fit_note("x" * 2000) == "x" * 2000
    for note in ("x" * 2001, "\U0001f600" * 1500, "x" + "\U0001f600" * 1500):
        out = report._fit_note(note)
        assert out.endswith("…") and len(out.encode("utf-16-le")) // 2 <= 2000


def test_the_limits_are_the_services():
    """The service's values: change both together. The text's
    limit is the tracker's own for a ticket's description, lower than the service's."""
    assert report.TICKET_CHARS < 250_000
    assert (report.MAX_FILES, report.MAX_FILE_BYTES, report.MAX_NOTE) == (60, 40 * 1024 * 1024, 2000)


def test_the_ticket_has_the_final_script_once_and_each_round_as_its_changes(folder, tmp_path):
    """The ticket: no round's script in full, the final script once, the changes of each round and to the final
    script; short steps. The page keeps every round's script and the steps whole."""
    session = _transcript(tmp_path, folder)
    page = report.build(folder, session).read_text()
    ticket = (folder / "report" / "ticket.md").read_text()
    assert "+++ Script, round" not in ticket and "*Script, round 1: the final script below, with the later changes undone.*" in ticket
    assert ticket.count("+++ Final script") == 1 and "+++ Changes from round 1" in ticket
    assert "+++ Changes from the last round to the final script" in ticket      # the docstring came after the last run
    assert "Script, round 1" in page and "Script, round 2" in page
    steps = ticket.split("+++ Steps, in order")[1].split("\n+++")[0]
    assert all(len(x) < report.STEP_CHARS + 40 for x in steps.splitlines())


def _fake_service(monkeypatch, fail=False):
    import urllib.request

    from generator_jukebox import Client

    sent = []

    def fake_request(self, method, path, *, body=None, **kw):
        sent.append((method, path, body))
        if path == "/reports/uploads":
            return {"uploads": [{"name": f["name"], "uploadUrl": f"https://storage.example/{f['name']}",
                                 "assetUrl": f"https://uploads.tracker.invalid/{f['name']}"} for f in body["files"]]}
        if path == "/reports" and fail:
            raise RuntimeError("502 from the service")
        return {"id": "issue-1"}

    class Done:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b""

    monkeypatch.setattr(Client, "_request", fake_request)
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: Done())
    return Client(api_key="k" * 40, base_url="https://api.example/v1/jukebox"), sent


def test_a_ticket_too_long_comes_with_the_whole_report_and_the_page_says_it_was_sent(folder, tmp_path, monkeypatch):
    session = _transcript(tmp_path, folder)
    client, sent = _fake_service(monkeypatch)
    fit = report._fit
    monkeypatch.setattr(report, "_fit", lambda text, limit=3000: fit(text, limit))
    assert client.report(folder, transcript=session) == {"id": "issue-1"}
    ticket = [b for _, p, b in sent if p == "/reports"][0]
    assert {"name": report.FULL, "assetUrl": f"https://uploads.tracker.invalid/{report.FULL}"} in ticket["attachments"]
    assert len(ticket["feedback"]) <= 3000 and ticket["feedback"].startswith("# [jukebox feedback] box_scene")
    assert f"the whole report is attached ({report.FULL})" in ticket["feedback"]
    full = (folder / "report" / report.FULL).read_text()
    assert len(full) > 3000 and "+++ Steps, in order" in full and "https://uploads.tracker.invalid/" in full
    assert any(f["contentType"] == "text/markdown" for _, p, b in sent if p == "/reports/uploads" for f in b["files"])
    page = (folder / "report" / "index.html").read_text()
    assert "Sent: report issue-1" in page and "not sent" not in page
    assert json.loads((folder / "report" / "sent.json").read_text())["status"] == "sent"


def test_a_sending_that_failed_is_said_on_the_page(folder, tmp_path, monkeypatch):
    session = _transcript(tmp_path, folder)
    client, sent = _fake_service(monkeypatch, fail=True)
    with pytest.raises(RuntimeError):
        client.report(folder, transcript=session)
    page = (folder / "report" / "index.html").read_text()
    assert "Sending failed: RuntimeError: 502 from the service" in page and "Draft, not sent" not in page
    assert json.loads((folder / "report" / "sent.json").read_text())["status"] == "failed"
    assert not (folder / "report" / report.FULL).exists()          # short enough: no whole report beside it
