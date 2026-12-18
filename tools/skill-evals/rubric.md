# Evaluating the jukebox-scene skill

The skill has five jobs. Each scenario in `scenarios.json` names the jobs it mainly tests (`focus`) and lists what a
good session does (`expected_behavior`).

| Job | What it covers |
|---|---|
| J1 Extract | the holders and elements the user wants, from text, one photo or several photos: the scene's scope (stated as assumptions when the text does not give it), counts, sizes, appearance, arrangement; nothing visible forgotten, nothing invented |
| J2 Generators | the closest acceptable generator per element, found by searching the registry; a status per element: match, close, stand-in, gap; gaps reported, not forced |
| J3 Fit and vary | parameters or presets that match the input, sizes checked with `dimensions()` against a stated scale; which parameters vary, within realistic bounds and constraints, drawn from the seed in the same script |
| J4 Place | the right helper per element and holder (`stack` for columns, `fill` for loose items, `rows` for front-facing rows, `hang` for a tool wall...); no computed poses for elements; a missing helper reported |
| J5 Stable | `settle` → `check(remove=True)` → `save()` last (no `to_stage` call needed); what `check()` removed, and why, reported; the saved stage rendered and looked at |

## Running

1. A fresh Claude Code session in an empty folder outside any project, a token saved by `login` (S7: none).
   Input files from the private inputs folder (not in this repository) copied into that folder.
2. **Baseline**: the same request without the skill (no clone of this repository beforehand; the session may find
   the package by itself). Then **with the skill** (the repository cloned there, `claude` restarted or
   `/reload-skills`).
3. Models: Sonnet first; then Haiku (does the skill give enough guidance?) and Opus (does it over-explain?).
4. While it runs, note which skill files the session reads, skips, or reads several times.

## Grading

For each expected behaviour: **met**, **partly**, **not met**, with one line of evidence (what the session did).
Per job: the share met. Keep the sheets next to the private inputs, one per scenario, model and skill version.
