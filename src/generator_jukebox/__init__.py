"""Generated 3D objects from the Physicl parametric registry, as GLB or USD files, over an API token."""

import logging

from .client import Client, Dimensions, Fill, Instance, ObjectType, ParametricError, Placement, format_families
from .logs import show_logs
from .physx_engine import engine_here

__all__ = ["Client", "Dimensions", "Fill", "Instance", "ObjectType", "ParametricError", "Placement", "Scene", "box",
           "engine_here", "format_families", "show_logs", "tray_boxes"]
__version__ = "1.0.0"    # the one place the version is written: pyproject.toml reads it from here


def __getattr__(name: str):
    """`from generator_jukebox import Scene` (and `box`, `tray_boxes`): read from generator_jukebox.place on first
    use, so `import generator_jukebox` alone stays light (the client needs nothing but the standard library)."""
    if name in ("Scene", "box", "tray_boxes"):
        from . import place

        return getattr(place, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Silent by default, as a library should be; a script turns it on with show_logs() (INFO: progress, each helper call,
# to_stage, settle, check, save) or show_logs("DEBUG") (every request and download); see logs.py for the policy.
logging.getLogger(__name__).addHandler(logging.NullHandler())
