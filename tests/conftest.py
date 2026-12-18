"""Shared by every test: a scene on the stand-in client (fakes.py), and the package's logger put back as it was, so show_logs() in one test (handlers, no
propagation to the root logger) cannot hide another test's log records from caplog."""
import logging

import pytest

from fakes import Client
from generator_jukebox import logs
from generator_jukebox.place import Scene


@pytest.fixture
def scene(tmp_path):
    return Scene(Client(), assets=tmp_path / "assets", res=0.004, seed=1)


@pytest.fixture(autouse=True)
def _package_logger_as_found():
    logger = logging.getLogger("generator_jukebox")
    handlers, level, propagate, started = list(logger.handlers), logger.level, logger.propagate, set(logs._STARTED)
    yield
    for h in list(logger.handlers):
        if h not in handlers:
            logger.removeHandler(h)
            h.close()
    for h in handlers:
        if h not in logger.handlers:
            logger.addHandler(h)
    logger.setLevel(level)
    logger.propagate = propagate
    logs._STARTED.clear()
    logs._STARTED.update(started)
