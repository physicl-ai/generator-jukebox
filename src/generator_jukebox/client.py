"""Client for the Physicl parametric object service.

Ask for objects of a registry type and get GLB or USD files back: one instance (the defaults, a preset, or explicit
parameters) or a set of variations, plus the catalogue and the objects' dimensions. Standard library only, so it runs
inside Isaac Sim's bundled Python.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import random
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

log = logging.getLogger(__name__)     # generator_jukebox.client: progress at INFO, each request and download at DEBUG,
                                      # retries WARNING (policy: logs.py)
PROGRESS_EVERY = 10.0    # seconds between progress lines while objects are fetched (the first after 5 s)

DEFAULT_BASE_URL = "https://api.generator.physicl.ai/v1/jukebox"         # the hosted API, production
# Where a user gets a token: the generator app of the same deployment (a token from the production app works only
# with the production service, one from another deployment's app only with that deployment's service).
TOKEN_APP_URL = "https://generator.physicl.ai/api-keys"
KEY_HELP = (f"get an API token from the Physicl generator app, {TOKEN_APP_URL}, then run python -m generator_jukebox.login, "
            f"or set PHYSICL_API_KEY (a token made in another deployment's app works only with that deployment: "
            f"also set PHYSICL_API_URL to its URL)")


def environment(base_url: str) -> str:
    """Which deployment a base URL is: "production" (the default), "test", or "other"."""
    url = base_url.strip().rstrip("/")
    return "production" if url == DEFAULT_BASE_URL else "test" if ".test." in url else "other"


def token_app(base_url: str) -> str:
    """The generator app whose tokens the service at `base_url` accepts."""
    return TOKEN_APP_URL if environment(base_url) == "production" else f"the generator app of {base_url.strip().rstrip('/')}"


MAX_PER_CALL = 10        # variations per request: the service caps a call so it stays under the request timeout (about 30 s)


RESEEDS = 5              # instances(on_error="reseed"): other seeds tried for an object with no valid variation
NO_VARIATION = "No valid variation found"  # how the service words that refusal; its other 422s no seed can change
RETRY_STATUS = (429, 500, 502, 503, 504)   # throttled, or a server error that passes: sent again after a wait


class ParametricError(Exception):
    """An error from the service: `status` is the HTTP status, `issues` the generator's validation issues."""

    def __init__(self, status: int, message: str, issues: Sequence[Mapping[str, Any]] = ()):
        super().__init__(f"{status}: {message}")
        self.status = status
        self.message = message
        self.issues = list(issues)


@dataclass(frozen=True)
class Dimensions:
    """Axis-aligned bounding box in metres, registry frame: Y up, front +Z, base on y = 0."""

    size: tuple[float, float, float]
    min: tuple[float, float, float]
    max: tuple[float, float, float]
    center: tuple[float, float, float]

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "Dimensions":
        return cls(*(tuple(d[k]) for k in ("size", "min", "max", "center")))  # type: ignore[arg-type]


@dataclass
class Instance:
    """One generated object: what it is, how it was made, and where its file is."""

    slug: str
    version: str
    format: str
    quality: str
    seed: int | None
    params: dict[str, Any]
    provenance: str
    dimensions: Dimensions
    hash: str
    url: str = field(repr=False)   # a signed link: kept out of prints and tracebacks
    bytes: int
    triangles: int
    generator_id: str | None = None   # the registry id (the parametric app names generators by it)
    # What the object stands for in the scene, as the script said when requesting it (wanted, match, role): sent
    # again with any later request for the same object (its USD version at to_stage), for usage statistics.
    intent: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    # Its mass in a simulation, when the script gives one (kg, or kg/m³ over its colliders): kept here, never
    # sent to the service; otherwise the mass its USD file carries. See `Client.instance(mass=, density=)`.
    mass: float | None = field(default=None, compare=False)
    density: float | None = field(default=None, compare=False)
    # The service's id of the request that made it (its `x-request-id`: the job id in its logs, usage records and
    # the stored file's metadata), to trace it later; None from an older service.
    request_id: str | None = field(default=None, compare=False)
    _client: "Client | None" = field(default=None, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Mapping[str, Any], client: "Client") -> "Instance":
        return cls(
            slug=d["slug"], version=d["version"], format=d["format"], quality=d["quality"], seed=d.get("seed"),
            params=dict(d.get("params") or {}), provenance=d.get("provenance", ""),
            dimensions=Dimensions.from_json(d["dimensions"]), hash=d["hash"], url=d["url"],
            bytes=d.get("bytes", 0), triangles=d.get("triangles", 0), generator_id=d.get("generatorId"),
            _client=client,
        )

    def download(self, directory: str | os.PathLike[str] = "physicl-assets") -> Path:
        """Save the file into `directory` (cached by content hash). GLB: the .glb path. USD: the package is
        unzipped into its own folder and the path of its root layer is returned."""
        if self._client is None:
            raise RuntimeError("This instance is not bound to a client")
        return self._client.download(self, directory)


@dataclass(frozen=True)
class ObjectType:
    """A generator of the registry, as `Client.objects()` and `Client.families()` list it: `slug` (what `instance()`
    and `variations()` take, e.g. "containers/packaging/can"), `title`, `category` (the slug's first part),
    `version`, `description`, `tags`, `usage_categories`, `preset_count`, `status` (the registry's review: "ready",
    "beta" or "hidden", not reviewed or not for use; None when it has none). Its parameters and presets:
    `Client.describe(slug)`."""

    slug: str
    title: str
    category: str
    version: str
    description: str = ""
    tags: tuple[str, ...] = ()
    usage_categories: tuple[str, ...] = ()
    preset_count: int = 0
    status: str | None = None


@dataclass(frozen=True)
class Placement:
    """One object of a fill, at rest: its origin's position (metres) and rotation (quaternion x, y, z, w), in the
    registry frame (Y up, front +Z) relative to the container's origin. `moved`: how far `physics.settle` moved it from
    where it was packed (metres; 0 before settling)."""
    instance: Instance
    position: tuple[float, float, float]
    rotation: tuple[float, float, float, float]
    moved: float = 0.0


@dataclass(frozen=True)
class Fill:
    """A container and the objects packed into it (on the client, see `pack`)."""
    container: Instance
    items: tuple[Placement, ...]
    seed: int
    stats: Mapping[str, Any]



def _version() -> str:
    """The installed package's version (sent as the user agent: the service's usage records read it)."""
    from . import __version__

    return __version__



def _deprecated(what: str) -> None:
    import warnings

    warnings.warn(f"{what} is deprecated since 1.0 and will be removed in 2.0: use Scene (generator_jukebox.place)",
                  DeprecationWarning, stacklevel=3)

MATCHES = ("match", "close", "stand-in")
ROLES = ("holder", "object")


def _scenario_id(name: str) -> str:
    """A scene's name as the scenario id the service accepts: letters, digits and _.:- only, at most 64."""
    import re

    return re.sub(r"[^A-Za-z0-9_.:-]+", "-", name.strip()).strip("-")[:64] or "unnamed"


def _default_scenario() -> str:
    """The running script, by a hash of its absolute path (the same script gives the same id; no path is sent)."""
    import hashlib
    import sys

    script = sys.argv[0] if sys.argv and sys.argv[0] not in ("", "-c", "-") else ""
    if not script:
        return "s_interactive"
    return "s_" + hashlib.sha256(os.path.realpath(script).encode()).hexdigest()[:16]


def _physics_ok(mass: float | None, density: float | None) -> None:
    if mass is not None and density is not None:
        raise ValueError("give mass= or density=, not both")
    for name, v in (("mass", mass), ("density", density)):
        if v is not None and not v > 0:
            raise ValueError(f"{name}= must be positive, got {v!r}")


def _request_id(headers: Any) -> str | None:
    """The service's request id from a response's headers (None when it gives none)."""
    if not headers:
        return None
    return next((headers.get(k) for k in ("x-request-id", "x-amzn-requestid", "x-amz-request-id") if headers.get(k)),
                None)


def _made(inst: "Instance") -> None:
    """One log line per object made: generator, format, content hash and the request that made it."""
    log.debug("object %s (%s): hash %s, request %s", inst.slug, inst.format, inst.hash, inst.request_id,
              extra={"event": "instance", "slug": inst.slug, "format": inst.format, "hash": inst.hash,
                     "request_id": inst.request_id, "seed": inst.seed})


def _intent(wanted: str | None, match: str | None, role: str | None, batch: int | None) -> dict[str, str]:
    """Headers for one request: what the object stands for, how well it matches, its role, the batch size."""
    if match is not None and match not in MATCHES:
        raise ValueError(f"match must be one of {MATCHES}")
    if role is not None and role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    h = {}
    if wanted:
        h["x-jukebox-wanted"] = urllib.parse.quote(str(wanted)[:80], safe=" ")
    if match:
        h["x-jukebox-match"] = match
    if role:
        h["x-jukebox-role"] = role
    if batch:
        h["x-jukebox-batch"] = str(int(batch))
    return h


def token_path() -> Path:
    """Where `python -m generator_jukebox.login` keeps the token: $PHYSICL_TOKEN_PATH, else
    $XDG_CONFIG_HOME/physicl/token, else ~/.config/physicl/token. The file holds the token alone."""
    if os.environ.get("PHYSICL_TOKEN_PATH"):
        return Path(os.environ["PHYSICL_TOKEN_PATH"]).expanduser()
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config").expanduser() / "physicl" / "token"


def stored_token() -> str | None:
    """The token saved by login, or None (no file, or an unreadable or empty one)."""
    try:
        return token_path().read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


class Client:
    """Client for the parametric object service.

    >>> pc = Client()          # token: api_key=, else PHYSICL_API_KEY, else the file python -m generator_jukebox.login wrote
    >>> pc.objects(q="carton")                                   # find generators; pc.describe(slug): parameters, presets
    >>> cartons = pc.variations("containers/packaging/cartons-milk-juice", 12, seed=1)
    >>> Scene(pc).scatter(table, cartons, region=...)            # the scene downloads what it places
    """

    def __init__(self, api_key: str | None = None, base_url: str | None = None, timeout: float = 300.0,
                 retries: int = 4, parallel: int = 8, check_server: bool = True):
        """`api_key`: the API token; else the environment variable PHYSICL_API_KEY, else the file
        `python -m generator_jukebox.login` saved. None of them: ValueError. `base_url`: the API's base URL; else
        PHYSICL_API_URL, else the hosted API (production). `timeout`: seconds per request. `retries`: how many times a
        throttled or failed request (429, 500, 502, 503, 504) is sent again, with backoff. `parallel`: requests sent
        at once by `instances()` and `variations()` (keep it under about 30: the service rate-limits requests).
        `check_server`: ask the server's version once now and log it (`server_version()`)."""
        self.scene_context: dict[str, Any] = {}
        # As Hugging Face does: the argument, else the environment variable, else the token file written by login.
        self.api_key = api_key or os.environ.get("PHYSICL_API_KEY") or stored_token()
        if not self.api_key:
            raise ValueError(f"no API key found: {KEY_HELP}")
        # A key is sent as a header. Space around it (a line end from a file or a shell) is dropped; anything else a
        # header cannot carry is refused here, without the value: urllib's own error would print the key.
        self.api_key = self.api_key.strip()
        if not self.api_key or any(not 32 < ord(c) < 127 for c in self.api_key):
            raise ValueError("the API key holds characters a key cannot have (spaces, line ends, non-ASCII): "
                             "check how PHYSICL_API_KEY was set")
        # The API's base URL, paths below it (/objects...): https://api.generator.physicl.ai/v1/jukebox, or
        # another deployment's. A bare .../v1 (the former convention) gets /parametric.
        self.base_url = (base_url or os.environ.get("PHYSICL_API_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
        if urllib.parse.urlsplit(self.base_url).scheme not in ("http", "https"):
            raise ValueError(f"PHYSICL_API_URL must start with https:// (or http://): {self.base_url!r}")
        if self.base_url.endswith("/v1"):
            self.base_url += "/parametric"
        self.timeout = timeout
        self.retries = retries
        self.parallel = parallel
        # Where the time goes (for profiling): service requests and file downloads.
        self.timing = {"requests": 0, "request_s": 0.0, "downloads": 0, "download_s": 0.0, "download_bytes": 0}
        # Progress while objects are fetched (INFO every PROGRESS_EVERY s): objects received, reused from storage,
        # retries. Counted from several threads (parallel requests).
        import threading

        self.counts = {"objects": 0, "reused": 0, "retries": 0}
        self._lock = threading.Lock()
        self._t0: float | None = None
        self._last_progress = 0.0
        # The server this client talks to, asked once now and logged: {service, version, build, generators}, or None
        # when it cannot be reached or does not report it (later calls raise as usual).
        self.server: dict[str, Any] | None = self.server_version() if check_server else None

    def server_version(self) -> dict[str, Any] | None:
        """The API server's identity (GET /version): service, version, build (the commit it runs), number of
        generators; logged at INFO. None, with a warning, when the server cannot be reached or is too old to say."""
        try:
            info = self._request("GET", "/version", retries=0)
        except ParametricError as e:
            if e.status == 404:
                log.warning("connected to %s: the server does not report its version (older than this client)", self.base_url)
            else:
                log.warning("cannot get the server's version from %s: %s", self.base_url, e)
            return None
        log.info("connected to %s: %s %s (build %s), %s generators", self.base_url, info.get("service", "?"),
                 info.get("version", "?"), info.get("build", "?"), info.get("generators", "?"))
        return info

    # -- catalogue --------------------------------------------------------------------------------------------
    def objects(self, *, category: str | None = None, q: str | None = None, tag: str | None = None,
                usage: str | None = None, status: str | Iterable[str] | None = "ready") -> list[ObjectType]:
        """The object types available, filtered by top-level category, free text, tag, usage category and review
        status: by default the generators reviewed as ready only. `status`: "ready", "beta", "hidden", "none" (no
        status yet), several (`status=("ready", "beta")`), or None for every generator whatever its status."""
        if status is not None and not isinstance(status, str):
            status = ",".join(status)
        query = {k: v for k, v in dict(category=category, q=q, tag=tag, usage=usage, status=status).items() if v}
        data = self._request("GET", "/objects", query=query)
        return [ObjectType(slug=o["slug"], title=o["title"], category=o["category"], version=o["version"],
                           description=o.get("description", ""), tags=tuple(o.get("tags", ())),
                           usage_categories=tuple(o.get("usageCategories", ())), preset_count=o.get("presetCount", 0),
                           status=o.get("status"))
                for o in data["objects"]]

    def families(self, *, category: str | None = None,
                 status: str | Iterable[str] | None = "ready") -> dict[str, dict[str, list[ObjectType]]]:
        """The registry as a tree: family (the slug's first part, e.g. "containers") -> sub-family (the first two
        parts, e.g. "containers/packaging") -> its generators (ObjectType: slug, title, version, tags, usage
        categories, preset count), each level sorted, largest families first. `category` keeps one family; `status`
        as in `objects()` (default: ready only; None: all). `format_families(pc.families())` gives a readable summary."""
        tree: dict[str, dict[str, list[ObjectType]]] = {}
        for o in self.objects(category=category, status=status):
            parts = o.slug.split("/")
            tree.setdefault(parts[0], {}).setdefault("/".join(parts[:2]), []).append(o)
        out = {}
        for fam in sorted(tree, key=lambda f: (-sum(len(v) for v in tree[f].values()), f)):
            subs = tree[fam]
            out[fam] = {sub: sorted(subs[sub], key=lambda o: o.slug)
                        for sub in sorted(subs, key=lambda s_: (-len(subs[s_]), s_))}
        return out

    def describe(self, slug: str) -> dict[str, Any]:
        """Parameters (type, unit, min/max/step, options, default) and presets (name, label, values) of a type, and
        its `status` (as `ObjectType.status`)."""
        return self._request("GET", f"/objects/{_quote(slug)}")

    # -- instances --------------------------------------------------------------------------------------------
    def instance(self, slug: str, *, preset: str | None = None, params: Mapping[str, Any] | None = None,
                 seed: int | None = None, jitter: float | None = None, random: bool = False, format: str = "glb",
                 quality: str = "preview", wanted: str | None = None, match: str | None = None,
                 role: str | None = None, mass: float | None = None, density: float | None = None,
                 _batch: int = 1) -> Instance:
        """One object. Without `params`: the generator's defaults, or `preset`, with a small variation drawn from
        `seed` (sizes within ±jitter of their value, angles and shape factors within ±jitter of their range; colours
        kept; jitter defaults to 0.08, at most 0.5; 0 gives the exact defaults or preset). With `params`: exactly those, on the defaults or
        preset. `random=True` draws every parameter within its limits: valid, not necessarily realistic.

        `wanted`, `match`, `role` (optional, usage statistics only): what the object stands for in the scene, as the
        user would name it ("conveyor belt"), how well this generator matches it ("match", "close", "stand-in"), and
        whether it is a "holder" (something things are placed on or in) or an "object" (something placed).

        `mass` (kg) or `density` (kg/m³ over its colliders: about 2300 for stoneware, 1000-1200 for plastic,
        600 for wood): its mass when it moves in a simulation (placed, or a released holder), instead of the one its
        USD file carries. For an object whose file has none or the 1 kg placeholder some generators write (`to_stage`
        warns). Not sent to the service: the object made is the same."""
        _physics_ok(mass, density)
        body = _clean(preset=preset, params=dict(params or {}), seed=seed, jitter=jitter, random=random or None,
                      format=format, quality=quality)
        data, rid = self._request("POST", f"/objects/{_quote(slug)}/instances", body=body,
                                  extra_headers=_intent(wanted, match, role, _batch), with_id=True)
        inst = Instance.from_json(data["instance"], self)
        inst.request_id = rid
        _made(inst)
        inst.intent = {k: v for k, v in (("wanted", wanted), ("match", match), ("role", role)) if v}
        inst.mass, inst.density = mass, density
        self._count([data["instance"]])
        return inst

    def variations(self, slug: str, count: int | None = None, *, kind: str = "around", seed: int | None = None,
                   preset: str | None = None, params: Mapping[str, Any] | None = None,
                   vary: Mapping[str, Sequence[Any]] | None = None, items: Iterable[Mapping[str, Any]] | None = None,
                   jitter: float | None = None, format: str = "glb", quality: str = "preview",
                   wanted: str | None = None, match: str | None = None, role: str | None = None,
                   mass: float | None = None, density: float | None = None) -> list[Instance]:
        """Several objects of one type, reproducible from `seed`.

        kind="around"         (default) the defaults, or `preset`, each object with every continuous number within
                              ±`jitter` (default 0.08; above 0, at most 0.5: the service refuses 0, which would
                              make n copies: for copies, `[pc.instance(slug, jitter=0)] * n`) of it: colours,
                              options and counts kept. Or `vary` instead:
                              only those keys drawn, {"key": (min, max)} or {"key": [value, ...]}
        kind="around-preset"  the same, with `preset` required
        kind="random"         every parameter drawn within its limits: valid, not necessarily realistic
        kind="seed-only"      same `preset`/`params`, a new seed per object (the generator's own variation)
        kind="list"           one object per entry of `items`: [{"preset": ...}, {"params": {...}}, ...]

        `wanted`, `match`, `role`, `mass`, `density`: as in `instance()`, for the whole set.
        """
        _physics_ok(mass, density)
        items = [dict(i) for i in items] if items is not None else None
        total = len(items) if items is not None else (count or 1)
        if seed is None:                                  # one seed for every call, so the set is one reproducible set
            seed = random.randint(1, 2147483647)
        # The service makes at most MAX_PER_CALL per request: larger sets go as several requests (in parallel), each
        # with its start index, so items keep the seeds they would have in one call.
        def chunk(start):
            n = min(MAX_PER_CALL, total - start)
            body = _clean(count=None if items is not None else n, kind=kind, seed=seed, preset=preset,
                          params=dict(params or {}) or None, vary={k: list(v) for k, v in (vary or {}).items()} or None,
                          items=items[start:start + n] if items is not None else None, jitter=jitter, format=format,
                          quality=quality, start=start or None)
            data, rid = self._request("POST", f"/objects/{_quote(slug)}/variations", body=body,
                                      extra_headers=_intent(wanted, match, role, total), with_id=True)
            said = {k: v for k, v in (("wanted", wanted), ("match", match), ("role", role)) if v}
            out = [Instance.from_json(i, self) for i in data["instances"]]
            self._count(data["instances"])
            for i in out:
                i.intent = dict(said)
                i.mass, i.density = mass, density
                i.request_id = rid
                _made(i)
            return out
        starts = list(range(0, total, MAX_PER_CALL))
        if len(starts) == 1:
            return chunk(0)
        return [i for part in self._all(chunk, starts, lambda a: f"{slug} from {a}") for i in part]

    def instances(self, requests: Iterable[tuple[str, Mapping[str, Any]]], *, on_error: str = "raise") -> list[Instance]:
        """Several single objects at once: `requests` = [(slug, {preset, params, seed, jitter, format, quality,
        wanted, match, role, mass, density}), ...], sent in parallel (`parallel` at a time); the instances come back in the same
        order. One request per object, as the hosted API expects; a whole scene's objects in one call.

        `on_error`: "raise" (default), one refused object fails the call, once every request was sent; "reseed", an
        object the service finds no valid variation for at its seed is asked for again with up to 5 other seeds,
        derived from its own (the same run gives the same objects), with a WARNING naming it; `Instance.seed` is the
        seed used. Any other error (a value out of range, an unknown preset) is raised either way."""
        if on_error not in ("raise", "reseed"):
            raise ValueError(f'on_error must be "raise" or "reseed", not {on_error!r}')
        reqs = [(slug, dict(kw)) for slug, kw in requests]
        one = self._reseeded if on_error == "reseed" else self.instance
        return self._all(lambda r: one(r[0], **r[1], _batch=len(reqs)), reqs, lambda r: r[0])

    def _reseeded(self, slug: str, *, seed: int | None = None, **kw) -> Instance:
        """`instance()`, with other seeds when the service finds no valid variation at `seed`. No seed: the service
        draws one at each request."""
        tried = seed
        for n in range(RESEEDS + 1):
            try:
                inst = self.instance(slug, seed=tried, **kw)
            except ParametricError as e:
                if n == RESEEDS or e.status != 422 or not e.message.startswith(NO_VARIATION):
                    raise
                refused = e
                if seed is not None:              # hashed: seed + 1 is often the next object's, and would copy it
                    tried = int(hashlib.sha256(f"{seed}:{slug}:{n}".encode()).hexdigest()[:8], 16) % 2147483646 + 1
                continue
            if n:
                log.warning("%s%s: no valid variation at seed %s, made with seed %s instead (%s)", slug,
                            f" ({kw['preset']})" if kw.get("preset") else "", seed, inst.seed, refused.message)
            return inst
        raise AssertionError("unreachable")

    def _all(self, call, args: Sequence[Any], label) -> list:
        """`call` on each of `args`, `parallel` at a time, results in order. Every request is sent even when one
        fails (what succeeded is stored by the service and reused, not made again); then one error says which failed
        and why, instead of the first failure hiding the others."""
        with ThreadPoolExecutor(max_workers=self.parallel) as pool:
            futures = [pool.submit(call, a) for a in args]
        failed = [(k, f.exception()) for k, f in enumerate(futures) if f.exception() is not None]
        if not failed:
            return [f.result() for f in futures]
        other = next((e for _, e in failed if not isinstance(e, ParametricError)), None)
        if other is not None or len(args) == 1:                      # a bug or an interrupt, or nothing to add: as it is
            raise other or failed[0][1]
        first = failed[0][1]
        lines = [f"#{k + 1} {label(args[k])}: {e}" for k, e in failed[:5]]
        more = f"; and {len(failed) - 5} more" if len(failed) > 5 else ""
        raise ParametricError(first.status, f"{len(failed)} of {len(args)} requests failed: " + "; ".join(lines) + more,
                              first.issues) from first

    def fill(self, container: str, contents: str, *, max_items: int = 30, container_preset: str | None = None,
             container_params: Mapping[str, Any] | None = None, container_seed: int | None = None,
             kind: str = "around", seed: int | None = None, preset: str | None = None,
             params: Mapping[str, Any] | None = None, vary: Mapping[str, Sequence[Any]] | None = None,
             items: Iterable[Mapping[str, Any]] | None = None, jitter: float | None = None,
             distinct: int | None = None, resolution: float | None = None,
             turns: int | None = None, format: str = "glb", quality: str = "preview",
             directory: str | os.PathLike[str] = "physicl-assets") -> Fill:
        """Deprecated since 1.0, removed in 2.0: use `Scene` (generator_jukebox.place).

        A container filled with variations of `contents`, packed on this machine: the service makes the container
        and the objects, then each object is packed where its middle rests lowest (long ones may lean or stand),
        until `max_items` (at most 500) or the container is full. The container must open upwards. The poses are
        packed, not settled: `physics.settle(fill)` drops them under gravity. The variation arguments are those of
        `variations()`; `distinct` makes only that many different objects and repeats them; `resolution` is the
        packing grid (metres, default 4 mm), `turns` the turns about the vertical tried (default 4). Files are
        downloaded into `directory`. Needs numpy (the `mujoco` extra)."""
        _deprecated("Client.fill")
        from .pack import fill as pack_fill

        return pack_fill(self, container, contents, max_items=max_items, container_preset=container_preset,
                         container_params=container_params, container_seed=container_seed, kind=kind, seed=seed,
                         preset=preset, params=params, vary=vary, items=items, jitter=jitter, distinct=distinct,
                         resolution=resolution, turns=turns, format=format, quality=quality, directory=directory)

    def dimensions(self, slug: str, *, preset: str | None = None, params: Mapping[str, Any] | None = None,
                   seed: int | None = None) -> Dimensions:
        """Bounding box of an object of this type with these parameters, without downloading a model."""
        body = _clean(preset=preset, params=dict(params or {}), seed=seed)
        return Dimensions.from_json(self._request("POST", f"/objects/{_quote(slug)}/dimensions", body=body))

    # -- feedback ---------------------------------------------------------------------------------------------
    def report(self, scene: str | os.PathLike[str] | None = None, *, rating: str | None = None,
               note: str | None = None, transcript: str | os.PathLike[str] | None = None) -> dict[str, str]:
        """Send a run's report to Physicl as a feedback report: the report page's content (the scene folder's renders,
        the agent's sections and scripts, the run's properties), redacted (home paths, emails, tokens), the renders
        uploaded, the `.scene.json` attached. The renders and the `.scene.json` go straight from this machine to
        Physicl's issue tracker (Linear), where the report is filed. `scene`: the scene folder (default: the working
        folder); `rating`: good, usable or poor; `transcript`: the Claude Code session file (default: the newest that
        worked there).
        Returns {"id"}: the report ID, which Physicl finds the report by. Nothing is sent without this call."""
        from . import report as _report

        return _report.send(self, scene, transcript, rating, note)

    # -- files ------------------------------------------------------------------------------------------------
    def download(self, instance: Instance, directory: str | os.PathLike[str] = "physicl-assets") -> Path:
        """Save `instance`'s file into `directory` and return its path: as `Instance.download()`. A scene script
        does not call it: `Scene` downloads what it adds and places."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if instance.format == "usd":
            folder = directory / instance.hash
            if not folder.exists():
                # Names unique to this process and thread: several jobs may share one assets folder and fetch the
                # same file at once. The first to finish keeps its folder; the others drop theirs.
                mine = _unique()
                archive = directory / f".{instance.hash}.{mine}.usd.zip"
                tmp = directory / f".{instance.hash}.{mine}.tmp"
                try:
                    self._fetch_fresh(instance, archive)
                    with zipfile.ZipFile(archive) as z:
                        z.extractall(tmp)
                    try:
                        tmp.rename(folder)
                    except OSError:
                        if not folder.exists():
                            raise
                finally:
                    archive.unlink(missing_ok=True)
                    shutil.rmtree(tmp, ignore_errors=True)
            return _usd_root(folder)
        path = directory / f"{instance.hash}.glb"
        if not path.exists():
            self._fetch_fresh(instance, path)
        return path

    def _fetch_fresh(self, instance: Instance, target: Path) -> None:
        """`_fetch` of the instance's file; when its signed link has expired (403 from storage: a long script
        downloads an object long after requesting it), the same object is requested again (its resolved
        parameters, seed, format, quality: the org's stored file, not a new generation) for a fresh link, once."""
        try:
            self._fetch(instance.url, target)
            return
        except ParametricError as e:
            same_origin = urllib.parse.urlsplit(instance.url).netloc == urllib.parse.urlsplit(self.base_url).netloc
            if e.status != 403 or same_origin:
                raise
        again = self.instance(instance.slug, params=instance.params, seed=instance.seed, format=instance.format,
                              quality=instance.quality, **instance.intent)   # the same object: same intent
        if again.hash != instance.hash:
            raise ParametricError(403, f"download of {target.name}: its link expired, and requesting "
                                       f"{instance.slug} again gave another object ({again.hash[:12]})")
        log.info("download of %s: link expired, refreshed", target.name)
        instance.url = again.url
        self._fetch(instance.url, target)

    # -- transport --------------------------------------------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        # The User-Agent keeps the old name (parametric-jukebox/<version>) until analytics reads the new one.
        h = {"x-api-key": self.api_key or "", "accept": "application/json",
             "user-agent": f"parametric-jukebox/{_version()}"}
        scenario, seed = self.scene_context.get("scenario") or _default_scenario(), self.scene_context.get("seed")
        h["x-jukebox-scenario"] = scenario
        if seed is not None:
            h["x-jukebox-seed"] = str(int(seed))
        return h

    def set_scene(self, name: str | None = None, seed: int | None = None) -> None:
        """Say which scene the next requests are for (usage statistics only: how objects are used and reused across
        scenes): `name` (else the running script, by a hash of its path: no path leaves the machine) and the run's
        `seed`. `Scene(client, seed=..., name=...)` calls it; the same script run again with the same seed counts once."""
        self.scene_context = {"scenario": _scenario_id(name) if name else None, "seed": seed}

    def _count(self, instances: Sequence[Mapping[str, Any]] = (), retries: int = 0) -> None:
        with self._lock:
            self.counts["objects"] += len(instances)
            self.counts["reused"] += sum(1 for i in instances if i.get("cached"))
            self.counts["retries"] += retries

    def _progress(self) -> None:
        """One INFO line every PROGRESS_EVERY seconds while objects are fetched: a long fetch is not silent."""
        now = time.perf_counter()
        with self._lock:
            if self._t0 is None:
                self._t0 = self._last_progress = now
            if now - self._t0 < 5 or now - self._last_progress < PROGRESS_EVERY:
                return
            self._last_progress = now
            c, t = dict(self.counts), dict(self.timing)
        took = int(now - self._t0)
        log.info("service: %d objects (%d reused from storage), %d files downloaded (%.0f MB), %d retries, %s",
                 c["objects"], c["reused"], t["downloads"], t["download_bytes"] / 2**20, c["retries"],
                 f"{took // 60}m{took % 60:02d}s" if took >= 60 else f"{took}s",
                 extra={"event": "fetch_progress", **c, "downloads": t["downloads"],
                        "download_mb": round(t["download_bytes"] / 2**20, 1), "elapsed_s": took})

    def _request(self, method: str, path: str, *, query: Mapping[str, str] | None = None,
                 body: Mapping[str, Any] | None = None, retries: int | None = None,
                 extra_headers: Mapping[str, str] | None = None, with_id: bool = False) -> Any:
        url = self.base_url + path + (("?" + urllib.parse.urlencode(query)) if query else "")
        data = json.dumps(body).encode() if body is not None else None
        headers = self._headers() | ({"content-type": "application/json"} if data else {}) | dict(extra_headers or {})
        started = time.perf_counter()
        self.timing["requests"] += 1
        ok = False
        rid = None
        try:
            out, rid = self._request_once(url, data, method, headers, self.retries if retries is None else retries)
            ok = True
            return (out, rid) if with_id else out
        except ParametricError as e:
            e.args = (f"{e.args[0]} ({method} {path})",)               # which request, among many sent in parallel
            raise
        finally:
            took = time.perf_counter() - started
            self.timing["request_s"] += took
            log.debug("%s %s %s in %.0f ms%s", method, path, "ok" if ok else "failed", 1000 * took,
                      f", request {rid}" if rid else "", extra={"request_id": rid} if rid else None)
            self._progress()

    def _request_once(self, url, data, method, headers, retries: int) -> Any:
        for attempt in range(retries + 1):
            req = urllib.request.Request(url, data=data, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read()), _request_id(r.headers)
            except urllib.error.HTTPError as e:
                payload = _json_or_none(e.read())
                if e.code in RETRY_STATUS and attempt < retries:
                    # Throttled, busy or a passing server error (many parallel requests): wait as asked, else back
                    # off with some jitter. Every request is safe to send again: the same request gives the same
                    # object, stored once.
                    after = e.headers.get("Retry-After") if e.headers else None
                    wait = float(after) if after and after.replace(".", "", 1).isdigit() else 2 ** attempt
                    log.warning("HTTP %d from the service, retry %d of %d in %.1f s", e.code, attempt + 1, retries, wait)
                    self._count(retries=1)
                    time.sleep(min(wait, 30) * (1 + 0.25 * random.random()))
                    continue
                # The server's own words, and its request number when it gives one (to find the request in its logs).
                detail = (payload or {}).get("error") or (payload or {}).get("message") or e.reason
                if e.code in (401, 403):  # the key refused: say where a valid one comes from
                    detail = (f"{detail}: the API key was refused by {self.base_url} ({environment(self.base_url)}). A "
                              f"token works only with the service of the app it was made in: production "
                              f"{TOKEN_APP_URL} (the default); another deployment's token needs PHYSICL_API_URL "
                              f"set to that deployment; check it, or make a new one")
                rid = _request_id(e.headers)
                raise ParametricError(e.code, f"{detail} [request {rid}]" if rid else detail,
                                      (payload or {}).get("issues", ())) from None
            except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError,
                    json.JSONDecodeError) as e:
                # No answer, or one cut short (a dropped connection, a read timeout, half a reply): the same wait
                # and retry, then one kind of error for the caller.
                why = getattr(e, "reason", None) or f"{type(e).__name__}: {e}"
                if attempt < retries:
                    log.warning("cannot reach the service (%s), retry %d of %d", why, attempt + 1, retries)
                    self._count(retries=1)
                    time.sleep(2 ** attempt * (1 + 0.25 * random.random()))
                    continue
                raise ParametricError(0, f"cannot reach {self.base_url}: {why}") from None
        raise AssertionError("unreachable")

    def _fetch(self, url: str, target: Path) -> None:
        # Presigned storage URLs carry their own authorisation: never send the API key to them.
        there, here = urllib.parse.urlsplit(url), urllib.parse.urlsplit(self.base_url)
        same_origin = (there.scheme, there.netloc) == (here.scheme, here.netloc)
        req = urllib.request.Request(url, headers=self._headers() if same_origin else {})
        tmp = target.with_name(f".{target.name}.{_unique()}.part")   # unique: parallel jobs may fetch the same file
        started = time.perf_counter()
        retries = 3
        for attempt in range(retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f)
                    said, got = r.headers.get("Content-Length") if r.headers else None, f.tell()
                if said is not None and said.isdigit() and int(said) != got:
                    # A connection cut short: never kept as the file (the cache is by content hash, for good).
                    raise http.client.IncompleteRead(b"", int(said) - got)
                os.replace(tmp, target)                               # atomic; the same content if another won
                break
            except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError) as e:
                # Storage (S3) can reset a connection or answer 5xx now and then: retry, as the AWS SDKs do.
                # Other HTTP errors (403: link expired, 404) are not transient: raise them at once.
                transient = e.code >= 500 if isinstance(e, urllib.error.HTTPError) else True
                if not transient or attempt == retries:
                    # Which file, and why; never the link (it is signed: whoever reads it can download).
                    code = e.code if isinstance(e, urllib.error.HTTPError) else 0
                    why = getattr(e, "reason", None) or f"{type(e).__name__}: {e}"
                    hint = ": the link has expired, request the object again" if code == 403 and not same_origin else ""
                    raise ParametricError(code, f"download of {target.name} from {there.netloc} failed "
                                                f"({why}){hint}") from None
                wait = 2 ** attempt * (1 + 0.25 * random.random())
                log.warning("download of %s failed (%s), retry %d of %d in %.1f s", target.name,
                            getattr(e, "code", None) or type(e).__name__, attempt + 1, retries, wait)
                self._count(retries=1)
                time.sleep(wait)
            finally:
                tmp.unlink(missing_ok=True)
        self.timing["downloads"] += 1
        self.timing["download_s"] += time.perf_counter() - started
        self.timing["download_bytes"] += target.stat().st_size
        log.debug("downloaded %s (%.1f MB)", target.name, target.stat().st_size / 2**20)
        self._progress()


def _unique() -> str:
    """A name part unique to this process and thread, for temporary files."""
    import threading

    return f"{os.getpid()}-{threading.get_ident()}"


def format_families(tree: Mapping[str, Mapping[str, Sequence["ObjectType"]]], examples: int = 4) -> str:
    """A readable summary of `Client.families()`: one line per family with its count, one per sub-family with its
    count and a few generator names."""
    lines = []
    for fam, subs in tree.items():
        lines.append(f"{fam} ({sum(len(v) for v in subs.values())})")
        for sub, objs in subs.items():
            names = ", ".join(o.slug.split("/")[-1] for o in objs[:examples]) + (", ..." if len(objs) > examples else "")
            lines.append(f"  {sub} ({len(objs)}): {names}")
    return "\n".join(lines)


def _quote(slug: str) -> str:
    return urllib.parse.quote(slug, safe="")


def _clean(**kw: Any) -> dict[str, Any]:
    return {k: v for k, v in kw.items() if v is not None and v != {}}


def _json_or_none(raw: bytes) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        return None


def _usd_root(folder: Path) -> Path:
    layers = sorted(p for p in folder.rglob("*") if p.suffix in (".usda", ".usdc", ".usd"))
    if not layers:
        raise ParametricError(0, f"no USD layer in {folder}")
    top = [p for p in layers if p.parent == folder]
    return (top or layers)[0]
