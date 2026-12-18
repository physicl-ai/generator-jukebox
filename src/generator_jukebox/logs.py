"""The jukebox's logs on screen (or in a file), in one call.

Policy:
- The package is silent unless a script asks (a library must not print by itself): `show_logs()` turns it on.
- INFO is progress a person wants to follow: the connection, objects fetched from the service (every few seconds
  during long fetches), each helper call, to_stage, settle (engine, movement), check (passed, failed), save.
- WARNING: something changed or went wrong but the run continues (an item check removed, a retry, a clamped
  parameter). DEBUG: every request and download, collision parts, timings.
- Never a secret: no API key, no presigned link (paths and object names only).
- `show_logs()` writes through its own handler on the `generator_jukebox` logger (not the root logger), so the lines
  also show inside Isaac Sim, whose app takes over Python's root logging and hides INFO; on stdout, which Isaac
  passes through as is (it labels anything on stderr "[Error]").
- A log file next to the run (`file=`): everything from DEBUG up, one JSON object per line (time, level, logger,
  message, and structured fields such as `event`), while the screen shows INFO. The file is the record of a run on a
  remote machine (the Isaac box) or in CI, read by tools; `json=True` also puts JSON on the screen.
- With a log file, each version of the running script is kept next to it, `.scripts/<hash>.py`, once, and every run
  is listed in `.scripts/runs.jsonl` (time, hash, script): a run's report shows which version made which round.
"""

from __future__ import annotations

import json as _json
import logging
import sys
from typing import IO

_LOGGER = "generator_jukebox"
_STANDARD = set(logging.LogRecord("", 0, "", 0, "", None, None).__dict__) | {"message", "asctime", "taskName"}


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {"time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S") + f".{int(record.msecs):03d}",
               "level": record.levelname, "logger": record.name, "message": record.getMessage()}
        for k, v in record.__dict__.items():          # structured fields passed with extra={...}
            if k not in _STANDARD and not k.startswith("_"):
                try:
                    _json.dumps(v)
                    out[k] = v
                except TypeError:
                    out[k] = str(v)
        if record.exc_info:
            out["error"] = self.formatException(record.exc_info)
        return _json.dumps(out, ensure_ascii=False)


_STARTED: set[str] = set()   # log files this process has already started (emptied once, then appended)


def show_logs(level: str | int = "INFO", json: bool = False, stream: IO[str] | None = None,
              file: str | bool | None = None, file_level: str | int = "DEBUG", file_json: bool = True) -> list[logging.Handler]:
    """Show the jukebox's logs from `level` up ("INFO": progress; "DEBUG": every request and download) on stdout (or
    `stream`; `json=True` for one JSON object per line), and with `file`, also append everything from `file_level` up
    (DEBUG by default: the full record) to that file, as JSON lines by default (`file_json=False`: plain text).
    The screen stays readable while the file keeps the whole run for later analysis. `file=True` names it after the
    running script, in the working folder (`my_scene.py` → `my_scene.log.jsonl`). `level=None` turns the screen
    off (file only). The file holds this run only: it is emptied the first time the run opens it (calling show_logs()
    again in the same run keeps what is already there). Calling it again replaces the previous setting. Returns the
    handlers."""
    logger = logging.getLogger(_LOGGER)
    for h in list(logger.handlers):
        if getattr(h, "_jukebox", False):
            logger.removeHandler(h)
            h.close()
    text = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
    handlers: list[logging.Handler] = []
    if level is not None:
        screen = logging.StreamHandler(stream or sys.stdout)
        screen.setFormatter(_JsonFormatter() if json else text)
        screen.setLevel(level)
        handlers.append(screen)
    if file is True:
        from pathlib import Path

        file = (Path(sys.argv[0]).stem if sys.argv and sys.argv[0] not in ("", "-c") else "jukebox") + ".log.jsonl"
    if file:
        import os

        key = os.path.abspath(file)
        to_file = logging.FileHandler(file, mode="a" if key in _STARTED else "w", encoding="utf-8")  # one run per file
        _STARTED.add(key)
        to_file.setFormatter(_JsonFormatter() if file_json else text)
        to_file.setLevel(file_level)
        handlers.append(to_file)
    for h in handlers:
        h._jukebox = True  # type: ignore[attr-defined]
        logger.addHandler(h)
    levels = [h.level for h in handlers] or [logging.WARNING]
    logger.setLevel(min(levels))
    logger.propagate = False      # not through the root logger (Isaac Sim's app reformats or hides it)
    if file:
        keep_script(os.path.dirname(os.path.abspath(file)))
    return handlers


_KEPT: set[str] = set()


def keep_script(folder: str, script: str | None = None) -> str | None:
    """Keep this version of the running script (`script`, default: the one Python was started with) in
    `<folder>/.scripts/<hash>.py` if it is not there yet, list the run in `.scripts/runs.jsonl` and log its hash.
    Once per process and folder. Returns the hash (None when no script file is running)."""
    import hashlib
    import os
    import time

    path = script or (sys.argv[0] if sys.argv and sys.argv[0].endswith(".py")
                      and os.path.basename(sys.argv[0]) != "__main__.py" else "")       # not `python -m tool`
    if not path or not os.path.isfile(path) or folder in _KEPT:
        return None
    _KEPT.add(folder)
    try:
        text = open(path, "rb").read()
        digest = hashlib.sha256(text).hexdigest()[:16]
        keep = os.path.join(folder, ".scripts")
        os.makedirs(keep, exist_ok=True)
        if not os.path.exists(os.path.join(keep, digest + ".py")):
            with open(os.path.join(keep, digest + ".py"), "wb") as f:
                f.write(text)
        with open(os.path.join(keep, "runs.jsonl"), "a", encoding="utf-8") as f:
            f.write(_json.dumps({"time": time.time(), "hash": digest, "script": os.path.basename(path)}) + "\n")
    except OSError:
        return None
    logging.getLogger(_LOGGER).debug("script %s, version %s", os.path.basename(path), digest,
                                    extra={"event": "script", "script": os.path.basename(path), "hash": digest})
    return digest
