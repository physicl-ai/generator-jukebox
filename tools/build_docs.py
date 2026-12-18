"""Build the package documentation from the code, and copy it into the Claude Code skill.

    python tools/build_docs.py            # writes docs/api.md, copies docs/*.md to the skill's references/,
                                          # docs/onboarding.md into README.md and AGENTS.md, and the critic's
                                          # checklist into the skill's step 6 (between markers)
    python tools/build_docs.py --check    # exit 1 if any of them is out of date (CI, tests)

docs/api.md is generated: every public call with its signature and its docstring, grouped by what a user does with
it. The other pages in docs/ are written by hand. The skill (.claude/skills/jukebox-scene/) reads the same pages from
its references/ folder, so it keeps working when the skill folder is copied elsewhere (~/.claude/skills/).
"""
from __future__ import annotations

import importlib
import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SKILL_REFS = ROOT / ".claude" / "skills" / "jukebox-scene" / "references"
sys.path.insert(0, str(ROOT / "src"))

# (title, intro, [(module, qualified name), ...]): the order a scene script uses them in.
SECTIONS = [
    ("The client: objects from the registry",
     "`from generator_jukebox import Client`. One object per request; files are downloaded once into an assets "
     "folder, cached by content hash.",
     [("client", "Client"), ("client", "Client.__init__"), ("client", "Client.server_version"),
      ("client", "Client.objects"), ("client", "Client.families"), ("client", "format_families"),
      ("client", "Client.describe"), ("client", "Client.dimensions"), ("client", "Client.instance"),
      ("client", "Client.instances"), ("client", "Client.variations"), ("client", "Client.set_scene"),
      ("client", "Client.download"), ("client", "Client.report"),
      ("client", "Instance"), ("client", "Instance.download"), ("client", "Dimensions"), ("client", "ObjectType"),
      ("client", "ParametricError")]),
    ("A scene and its fixed things",
     "`from generator_jukebox.place import Scene, box, tray_boxes`. Registry frame everywhere: Y up, front +Z, "
     "metres; an object's origin is at the middle of its base.",
     [("place", "Scene.__init__"), ("physx_engine", "engine_here"), ("place", "Scene.add"), ("place", "Scene.add_box"), ("place", "Scene.add_boxes"),
      ("place", "tray_boxes"), ("place", "Scene.add_file"), ("place", "Body"), ("place", "Body.mesh"),
      ("place", "box"), ("place", "Region"), ("place", "Scene.placed")]),
    ("Finding where to place",
     "Read the holder's geometry: its supports, its pockets, a part by name. `part=` on every helper takes a name "
     "prefix, a predicate on part names, a list of part indices, or `box(lo, hi)`.",
     [("place", "Scene.shelves"), ("place", "Scene.compartments"), ("place", "Scene.tallest")]),
    ("Placing helpers",
     "Each returns a `Report` (`placed`, `skipped`, `notes`). They place against the colliders physics uses, "
     "never into a fixed thing or an object already placed (by any helper), and keep clear of anything overhead. "
     "Choosing one: docs/helpers.md.",
     [("place", "Report"), ("place", "Scene.fill"), ("place", "Scene.pour"), ("place", "Scene.scatter"),
      ("place", "Scene.rows"), ("place", "Scene.stack"), ("place", "Scene.palletize"), ("place", "Scene.slots"),
      ("place", "Scene.hang")]),
    ("The stage, physics and checks",
     "Order: `settle()` -> `check(remove=True)` (and `hang_check()` after `hang`) -> `save()`; the stage is built by the first of them (`to_stage()` puts the scene on a stage of your own). "
     "For holders a robot will move (a cup to pick up, a tote to carry): `release(holders)` after placing, then "
     "`settle()` and `check()` again with them free.",
     [("place", "Scene.to_stage"), ("place", "Scene.settle"), ("place", "Scene.check"), ("place", "Scene.hang_check"),
      ("place", "Scene.release")]),
    ("Output",
     "`save()` is always the last step.",
     [("place", "Scene.export_glb"), ("place", "Scene.to_app"), ("place", "Scene.save")]),
    ("A run's report",
     "`python -m generator_jukebox.report build` from the scene's folder (the same function from Python), at the end "
     "of a run: the report built from the folder and the agent's Claude Code session; nothing is sent.",
     [("report", "build")]),
    ("Opening a saved scene in Isaac Sim",
     "`python -m generator_jukebox.isaac scene.usda [--headless] [--cpu] [--seconds S] [--max-drift M]` opens a saved "
     "stage in Isaac Sim, steps it and reports how far each object drifted; the same from Python:",
     [("isaac", "load")]),
    ("Lower level (rarely needed in a scene script)",
     "Used by `Scene`; useful to inspect a stage or a collider.",
     [("usd_physics", "mujoco_from_stage"), ("colliders", "compute"),
      ("place", "load_user_file"), ("place", "load_parts")]),
    ("Deprecated (removed in 2.0)",
     "The single-container path from before `Scene`, kept for existing scripts: each call warns "
     "(`DeprecationWarning`). New scripts use `Scene` and its helpers.",
     [("client", "Client.fill"), ("client", "Fill"), ("client", "Placement"), ("physics", "settle"),
      ("isaac", "add_fill"), ("isaac", "add_to_stage")]),
]

HEADER = """# API reference

Generated from the code by `tools/build_docs.py`: do not edit by hand. Signatures and descriptions are the package's
own docstrings. How to choose between the helpers: [helpers.md](helpers.md); install and configuration:
[setup.md](setup.md); rebuilding a scene from a photo: [photo-to-scene.md](photo-to-scene.md); known traps:
[pitfalls.md](pitfalls.md).
"""


def unquote(sig: str) -> str:
    """Annotations are strings here (postponed evaluation): drop their quotes, keep the defaults' ('glb')."""
    sig = re.sub(r":\s*'([^']*)'", r": \1", sig)
    sig = re.sub(r':\s*"([^"]*)"', r": \1", sig)
    return re.sub(r"-> '([^']*)'", r"-> \1", sig)


def entry(module: str, name: str) -> str:
    mod = importlib.import_module(f"generator_jukebox.{module}")
    obj = mod
    for part in name.split("."):
        obj = getattr(obj, part)
    doc = inspect.getdoc(obj) or ""
    if doc == inspect.getdoc(object.__init__):           # no docstring of its own: not Python's default one
        doc = ""
    if isinstance(obj, type):
        title = f"`{name}`"
        if doc.startswith(f"{obj.__name__}("):           # a dataclass's generated docstring: its fields
            title, doc = f"`{unquote(doc.splitlines()[0])}`", ""
        kind = "class"
    else:
        sig = str(inspect.signature(obj)).replace("(self, ", "(").replace("(self)", "()")
        sig = unquote(sig)
        title = f"`{name}{sig}`"
        kind = "method" if "." in name else "function"
    return f"### {title}\n\n*{kind}, `generator_jukebox.{module}`*\n\n{doc}\n" if doc else \
        f"### {title}\n\n*{kind}, `generator_jukebox.{module}`*\n"


def build_api() -> str:
    out = [HEADER]
    for title, intro, names in SECTIONS:
        out.append(f"\n## {title}\n\n{intro}\n")
        out.extend(f"\n{entry(m, n)}" for m, n in names)
    return "".join(out).rstrip() + "\n"


ONBOARDING = ("<!-- onboarding: copied from docs/onboarding.md by tools/build_docs.py -->", "<!-- /onboarding -->")


def with_onboarding(text: str) -> str:
    """`text` with docs/onboarding.md (its heading dropped, links re-rooted to docs/) between the ONBOARDING markers."""
    body = (DOCS / "onboarding.md").read_text().split("\n", 1)[1].strip()
    body = re.sub(r"\]\((?!https?:|/|#)([^)]+\.md)\)", r"](docs/\1)", body)
    start, end = ONBOARDING
    head, sep, rest = text.partition(start)
    if not sep:
        return text
    return f"{head}{start}\n{body}\n{end}{rest.partition(end)[2]}"


CRITIC = ROOT / ".claude/agents/jukebox-critic.md"
CHECKLIST = re.compile(r"(<!-- checklist: [^\n]*-->\n)(.*?)(<!-- /checklist -->)", re.S)


def with_checklist(text: str) -> str:
    """`text` with the critic agent's checklist (what a critique looks for) between its checklist markers, indented
    as the markers are: one list for the critic and for an agent that critiques without it."""
    source = CHECKLIST.search(CRITIC.read_text())
    if not source:
        return text

    def put(m: re.Match) -> str:
        indent = text[text.rfind("\n", 0, m.start()) + 1:m.start()]
        lines = [indent + x if x.strip() else x for x in source.group(2).rstrip("\n").split("\n")]
        return m.group(1) + "\n".join(lines) + "\n" + indent + m.group(3)

    return CHECKLIST.sub(put, text)


def main() -> int:
    check = "--check" in sys.argv
    wanted = {DOCS / "api.md": build_api()}
    # The one onboarding text, copied where a reader or a coding agent meets it first.
    for page in (ROOT / "README.md", ROOT / "AGENTS.md"):
        if page.exists():
            wanted[page] = with_onboarding(page.read_text())
    # The one checklist of a critique, from the critic agent into the skill's step 6.
    skill = SKILL_REFS.parent / "SKILL.md"
    if skill.exists() and CRITIC.exists():
        wanted[skill] = with_checklist(skill.read_text())
    for page in sorted(DOCS.glob("*.md")):
        text = wanted.get(page) or page.read_text()
        wanted[SKILL_REFS / page.name] = text
    # The skill carries its own copy of the stage renderer (a skill is used without the repository's tools/).
    wanted[SKILL_REFS.parent / "scripts" / "render_stage.py"] = (ROOT / "tools/stage_checks/render_stage.py").read_text()
    stale = [p for p, text in wanted.items() if not p.exists() or p.read_text() != text]
    if check:
        for p in stale:
            print(f"out of date: {p.relative_to(ROOT)} (run python tools/build_docs.py)")
        return 1 if stale else 0
    SKILL_REFS.mkdir(parents=True, exist_ok=True)
    for p in stale:
        p.write_text(wanted[p])
        print(f"wrote {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
