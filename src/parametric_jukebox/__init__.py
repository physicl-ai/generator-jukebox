"""The old name of generator_jukebox, kept so existing scripts run: `import parametric_jukebox` and
`from parametric_jukebox.place import Scene` give the same modules and objects as generator_jukebox, with one
FutureWarning. The alias goes in 2.0."""

import importlib
import sys
import warnings

import generator_jukebox as _new

warnings.warn("parametric_jukebox is renamed generator_jukebox; the old name works until 2.0",
              FutureWarning, stacklevel=2)

class _Finder:
    """Resolves parametric_jukebox.<sub> to generator_jukebox.<sub> (one module, two names)."""

    @staticmethod
    def find_spec(name, path=None, target=None):
        if not name.startswith(__name__ + ".") or name == __name__ + ".isaac":
            return None
        import importlib.util

        new = "generator_jukebox" + name[len(__name__):]
        return importlib.util.spec_from_loader(name, _AliasLoader(new))


class _AliasLoader:
    def __init__(self, new):
        self.new = new

    def create_module(self, spec):
        return importlib.import_module(self.new)

    def exec_module(self, module):
        pass


for _k, _v in list(sys.modules.items()):
    if _k.startswith("generator_jukebox."):             # already imported: the same object under the old name
        sys.modules.setdefault(__name__ + _k[len("generator_jukebox"):], _v)
sys.meta_path.insert(0, _Finder)

__all__ = list(_new.__all__)
__version__ = _new.__version__


def __getattr__(name):
    return getattr(_new, name)


def __dir__():
    return sorted(set(dir(_new)))
