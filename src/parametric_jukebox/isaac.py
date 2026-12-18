"""`python -m parametric_jukebox.isaac ...`: the old name of `python -m generator_jukebox.isaac` (until 2.0)."""

import runpy
import warnings

if __name__ == "__main__":
    warnings.warn("python -m parametric_jukebox.isaac is now python -m generator_jukebox.isaac; the old name works "
                  "until 2.0", FutureWarning, stacklevel=1)
    runpy.run_module("generator_jukebox.isaac", run_name="__main__", alter_sys=True)
else:
    from generator_jukebox.isaac import *  # noqa: F401,F403
