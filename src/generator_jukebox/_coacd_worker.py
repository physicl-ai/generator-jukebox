"""CoACD in its own process: `python -m generator_jukebox._coacd_worker READ_FD WRITE_FD`.

CoACD is native code; on some meshes it aborts (a C++ error or a bus error) and takes the whole Python process with
it, which no try/except catches. colliders.py sends each mesh here instead: if this process dies, only that mesh
falls back to its convex hull, and a new worker is started for the next one. Requests and answers are pickles,
length-prefixed, on two pipes of their own (CoACD may write to stdout).
"""

from __future__ import annotations

import os
import pickle
import struct
import sys


def _read(fd: int, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError
        buf += chunk
    return buf


def recv(fd: int):
    (n,) = struct.unpack("<Q", _read(fd, 8))
    return pickle.loads(_read(fd, n))


def send(fd: int, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    data = struct.pack("<Q", len(data)) + data
    while data:
        data = data[os.write(fd, data):]


def main(argv: list[str]) -> None:
    import coacd
    import numpy as np

    rfd, wfd = int(argv[0]), int(argv[1])
    coacd.set_log_level("error")
    while True:
        try:
            rid, pts, tris, kw = recv(rfd)                            # rid: the request's number, sent back with its answer
        except EOFError:
            return
        try:
            hulls = coacd.run_coacd(coacd.Mesh(np.asarray(pts, float), np.asarray(tris, np.int64)), **kw)
            send(wfd, ("ok", rid, [(np.asarray(v, float), np.asarray(f, np.int64)) for v, f in hulls]))
        except Exception as e:  # noqa: BLE001 - a Python-level error goes back to the caller
            send(wfd, ("error", rid, repr(e)))


if __name__ == "__main__":
    main(sys.argv[1:])
