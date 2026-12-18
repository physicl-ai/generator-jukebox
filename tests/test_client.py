"""The client against a stand-in for urllib: what is sent again after a wait, and what is raised at once. No network."""
import dataclasses
import http.client
import io
import json
import urllib.error

import pytest

from generator_jukebox import Client, ParametricError
from generator_jukebox import client as client_module

URL = "https://example.invalid/v1/jukebox"


class _Reply(io.BytesIO):
    headers = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _http(code, body=b"{}", headers=None):
    return urllib.error.HTTPError(URL, code, "error", headers or {}, io.BytesIO(body))


@pytest.fixture
def wire(monkeypatch):
    """`wire.answers`: what each call to the service gives, in order (an exception is raised, bytes are the reply).
    `wire.waits`: the sleeps between tries."""
    class Wire:
        answers, calls, waits = [], 0, []

    def urlopen(req, timeout=None):
        Wire.calls += 1
        a = Wire.answers.pop(0)
        if isinstance(a, BaseException):
            raise a
        return a if isinstance(a, _Reply) else _Reply(a)

    monkeypatch.setattr(client_module.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(client_module.time, "sleep", Wire.waits.append)
    return Wire


@pytest.fixture
def pc():
    return Client(api_key="test-key", base_url=URL, check_server=False)


@pytest.mark.parametrize("failure", [_http(500), _http(503), _http(429), urllib.error.URLError("refused"),
                                     TimeoutError("read timed out"), http.client.RemoteDisconnected("closed"),
                                     ConnectionResetError("reset"), b"{half a reply"])
def test_passing_failures_are_sent_again(wire, pc, failure):
    wire.answers = [failure, failure, json.dumps({"ok": 1}).encode()]
    assert pc._request("GET", "/objects") == {"ok": 1}
    assert wire.calls == 3 and len(wire.waits) == 2 and pc.counts["retries"] == 2


def test_retry_after_is_obeyed(wire, pc):
    wire.answers = [_http(429, headers={"Retry-After": "7"}), b"{}"]
    pc._request("GET", "/objects")
    assert 7 <= wire.waits[0] <= 7 * 1.25


def test_a_refused_request_is_raised_at_once(wire, pc):
    wire.answers = [_http(400, json.dumps({"error": "unknown preset", "issues": [{"path": "preset"}]}).encode())]
    with pytest.raises(ParametricError) as e:
        pc._request("POST", "/objects/x/instance", body={})
    assert wire.calls == 1 and e.value.status == 400 and e.value.issues == [{"path": "preset"}]
    assert "unknown preset" in str(e.value) and "POST /objects/x/instance" in str(e.value)


def test_a_server_that_stays_down_ends_as_one_kind_of_error(wire, pc):
    wire.answers = [_http(500, json.dumps({"error": "Internal Server Error"}).encode())] * 5
    with pytest.raises(ParametricError) as e:
        pc._request("GET", "/objects")
    assert wire.calls == 5 and e.value.status == 500
    wire.answers, wire.calls = [TimeoutError("read timed out")] * 5, 0
    with pytest.raises(ParametricError) as e:
        pc._request("GET", "/objects")
    assert wire.calls == 5 and e.value.status == 0 and "TimeoutError" in str(e.value)


def test_a_download_cut_short_is_fetched_again_not_kept(wire, pc, tmp_path):
    class Short(_Reply):
        headers = {"Content-Length": "10"}

    whole = Short(b"0123456789")
    wire.answers = [Short(b"01234"), whole]
    monkey_target = tmp_path / "file.glb"
    pc._fetch("https://files.invalid/x.glb", monkey_target)
    assert wire.calls == 2 and monkey_target.read_bytes() == b"0123456789"
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".part")]


def test_an_instance_prints_without_its_signed_link():
    from generator_jukebox.client import Dimensions, Instance

    i = Instance("a/b", "1", "glb", "high", 0, {}, "", Dimensions((1, 1, 1), (0, 0, 0), (1, 1, 1), (0.5, 0.5, 0.5)),
                 "abc", "https://files.invalid/x.glb?X-Amz-Signature=secret", 10, 12)
    assert "secret" not in repr(i) and "files.invalid" not in repr(i)


def test_each_object_keeps_the_request_that_made_it(wire, pc, caplog):
    made = {"slug": "a/b", "version": "1", "format": "glb", "quality": "preview", "seed": 3, "hash": "h1",
            "url": "https://files.invalid/x.glb", "dimensions": {"size": [1, 1, 1], "min": [0, 0, 0], "max": [1, 1, 1],
                                                                 "center": [0.5, 0.5, 0.5]}}
    one, two = _Reply(json.dumps({"instance": made}).encode()), _Reply(json.dumps({"instances": [made, made]}).encode())
    one.headers, two.headers = {"x-request-id": "req-1"}, {"x-request-id": "req-2"}
    wire.answers = [one, two]
    with caplog.at_level("DEBUG", logger="generator_jukebox.client"):
        assert pc.instance("a/b").request_id == "req-1"
        assert [i.request_id for i in pc.variations("a/b", 2, seed=1)] == ["req-2", "req-2"]
    assert any(getattr(r, "request_id", None) == "req-1" and "request req-1" in r.getMessage() for r in caplog.records)
    assert any(getattr(r, "event", None) == "instance" and r.hash == "h1" and r.request_id == "req-2"
               for r in caplog.records)


# -- configuration ------------------------------------------------------------------------------------------------
@pytest.fixture
def bare(monkeypatch, tmp_path):
    """No key or URL in the environment, and the token file in an empty folder of the test's own."""
    monkeypatch.delenv("PHYSICL_API_KEY", raising=False)
    monkeypatch.delenv("PHYSICL_API_URL", raising=False)
    monkeypatch.setenv("PHYSICL_TOKEN_PATH", str(tmp_path / "config" / "token"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_the_key_comes_from_the_argument_then_the_environment_then_the_login_file(bare, monkeypatch):
    with pytest.raises(ValueError, match="no API key found: get an API token from the Physicl generator app, https://generator.physicl.ai/api-keys, then"):
        Client(check_server=False)
    (bare / ".env").write_text("PHYSICL_API_KEY=from-dotenv\n")          # a .env is never read
    with pytest.raises(ValueError, match="generator_jukebox.login"):
        Client(check_server=False)
    (bare / "config").mkdir()
    (bare / "config" / "token").write_text("from-file\n")
    pc = Client(check_server=False)
    assert pc.api_key == "from-file" and pc.base_url == client_module.DEFAULT_BASE_URL
    monkeypatch.setenv("PHYSICL_API_KEY", "from-env")
    monkeypatch.setenv("PHYSICL_API_URL", "https://env.invalid/v1/jukebox/")
    pc = Client(check_server=False)
    assert pc.api_key == "from-env" and pc.base_url == "https://env.invalid/v1/jukebox"
    monkeypatch.setenv("PHYSICL_API_URL", "https://env.invalid/v1")
    assert Client(check_server=False).base_url == "https://env.invalid/v1/parametric"   # a bare /v1: the old form
    pc = Client(api_key="given", base_url=URL, check_server=False)
    assert pc.api_key == "given" and pc.base_url == URL
    assert pc._headers()["x-api-key"] == "given"


def test_a_key_a_header_cannot_carry_is_refused_without_being_printed(bare, monkeypatch):
    monkeypatch.setenv("PHYSICL_API_KEY", "  padded-key\n")
    assert Client(base_url=URL, check_server=False).api_key == "padded-key"        # space around it: dropped
    for bad in ("two\nlines-SECRET", "with space-SECRET", "clé-SECRET"):
        with pytest.raises(ValueError) as e:
            Client(api_key=bad, base_url=URL, check_server=False)
        assert "SECRET" not in str(e.value)
    with pytest.raises(ValueError, match="must start with https://"):
        Client(api_key="k", base_url="api.invalid/v1/jukebox", check_server=False)


# -- errors and downloads -----------------------------------------------------------------------------------------
def test_an_error_carries_the_servers_words_its_request_number_and_the_request(wire, pc):
    wire.answers = [_http(400, json.dumps({"error": "Unknown preset: nope"}).encode(), {"x-request-id": "req-42"})]
    with pytest.raises(ParametricError) as e:
        pc._request("POST", "/objects/a%2Fb/instances", body={})
    assert str(e.value) == "400: Unknown preset: nope [request req-42] (POST /objects/a%2Fb/instances)"


def _instance(fmt="glb", url="https://files.invalid/x.glb?X-Amz-Signature=secret"):
    from generator_jukebox.client import Dimensions, Instance

    return Instance("a/b", "1", fmt, "high", 0, {}, "", Dimensions((1, 1, 1), (0, 0, 0), (1, 1, 1), (0.5, 0.5, 0.5)),
                    "abc123", url, 10, 12)


def test_a_file_is_fetched_once_and_the_key_stays_with_the_service(monkeypatch, pc, tmp_path):
    sent = []

    def urlopen(req, timeout=None):
        sent.append((req.full_url, dict(req.header_items())))
        return _Reply(b"model")

    monkeypatch.setattr(client_module.urllib.request, "urlopen", urlopen)
    first, again = pc.download(_instance(), tmp_path), pc.download(_instance(), tmp_path)
    assert first == again == tmp_path / "abc123.glb" and first.read_bytes() == b"model" and len(sent) == 1
    assert not any("api-key" in k.lower() for k in sent[0][1])                     # storage: its link is its pass
    assert [p.name for p in tmp_path.iterdir()] == ["abc123.glb"]                  # nothing half-written left
    pc.download(dataclasses.replace(_instance(), hash="own", url=URL + "/files/own.glb"), tmp_path)
    assert any("api-key" in k.lower() for k in sent[1][1])                         # the service's own host: with it
    pc._fetch(URL.replace("https://", "http://") + "/files/plain.glb", tmp_path / "plain.glb")
    assert not any("api-key" in k.lower() for k in sent[2][1])                     # same host over http: without


def test_a_usd_package_is_unpacked_once(monkeypatch, pc, tmp_path):
    import zipfile

    pack = io.BytesIO()
    with zipfile.ZipFile(pack, "w") as z:
        z.writestr("object.usda", "#usda 1.0\n")
    calls = []
    monkeypatch.setattr(client_module.urllib.request, "urlopen",
                        lambda req, timeout=None: calls.append(1) or _Reply(pack.getvalue()))
    first, again = pc.download(_instance("usd"), tmp_path), pc.download(_instance("usd"), tmp_path)
    assert first == again and first.name == "object.usda" and len(calls) == 1
    assert [p.name for p in tmp_path.iterdir()] == ["abc123"]                      # no archive, no temporary folder


def _again(monkeypatch, pc, hash_="abc123", url="https://files.invalid/x.glb?X-Amz-Signature=fresh"):
    """pc.instance() answers the same object (or another hash) with a fresh link; the calls are kept."""
    asked = []

    def instance(slug, **kw):
        asked.append((slug, kw))
        return dataclasses.replace(_instance(), hash=hash_, url=url)

    monkeypatch.setattr(pc, "instance", instance)
    return asked


def test_a_failed_download_names_the_file_not_the_signed_link(monkeypatch, wire, pc, tmp_path):
    _again(monkeypatch, pc)
    wire.answers = [_http(403), _http(403)]                     # expired, and the fresh link refused too
    with pytest.raises(ParametricError) as e:
        pc.download(_instance(), tmp_path)
    assert e.value.status == 403 and "abc123.glb" in str(e.value) and "expired" in str(e.value)
    assert "secret" not in str(e.value) and "X-Amz" not in str(e.value) and "fresh" not in str(e.value)
    assert list(tmp_path.iterdir()) == []


def test_an_expired_link_is_refreshed_once_by_asking_for_the_same_object(monkeypatch, wire, pc, tmp_path):
    asked = _again(monkeypatch, pc)
    inst = dataclasses.replace(_instance(), params={"height": 0.1}, seed=7, intent={"wanted": "cup"})
    wire.answers = [_http(403), b"model"]
    path = pc.download(inst, tmp_path)
    assert path.read_bytes() == b"model" and wire.calls == 2 and inst.url.endswith("fresh")
    assert asked == [("a/b", {"params": {"height": 0.1}, "seed": 7, "format": "glb", "quality": "high",
                              "wanted": "cup"})]


def test_a_refresh_that_gives_another_object_is_refused(monkeypatch, wire, pc, tmp_path):
    _again(monkeypatch, pc, hash_="other9")
    wire.answers = [_http(403)]
    with pytest.raises(ParametricError) as e:
        pc.download(_instance(), tmp_path)
    assert e.value.status == 403 and "another object" in str(e.value) and wire.calls == 1
    assert list(tmp_path.iterdir()) == []


def test_other_download_errors_are_not_refreshed(monkeypatch, wire, pc, tmp_path):
    asked = _again(monkeypatch, pc)
    wire.answers = [_http(404)]
    with pytest.raises(ParametricError) as e:
        pc.download(_instance(), tmp_path)
    assert e.value.status == 404 and asked == []


def test_a_batch_sends_everything_and_says_which_requests_failed(monkeypatch, pc):
    """instances(): one bad request among many no longer hides the others; the error lists each failure."""
    sent = []

    def instance(slug, _batch=None, **kw):
        sent.append(slug)
        if slug.startswith("bad"):
            raise ParametricError(400, f"Unknown preset: {kw.get('preset')} (POST /objects/{slug}/instances)")
        return slug.upper()

    monkeypatch.setattr(pc, "instance", instance)
    assert pc.instances([("a/x", {}), ("b/y", {})]) == ["A/X", "B/Y"]                # in order
    with pytest.raises(ParametricError) as e:
        pc.instances([("a/x", {}), ("bad/one", {"preset": "p1"}), ("b/y", {}), ("bad/two", {"preset": "p2"})])
    assert sorted(sent[2:]) == ["a/x", "b/y", "bad/one", "bad/two"]                  # all four were sent
    text = str(e.value)
    assert e.value.status == 400 and "2 of 4 requests failed" in text
    assert "#2 bad/one: 400: Unknown preset: p1" in text and "#4 bad/two: 400: Unknown preset: p2" in text


def _refusing(monkeypatch, pc, refused, message="No valid variation found: depth = 0.105 is outside [0.103, 0.103]"):
    """`pc.instance` refuses the (slug, seed) pairs `refused(slug, seed)` says; returns the list of what was asked."""
    asked = []

    def instance(slug, seed=None, _batch=None, **kw):
        asked.append((slug, seed))
        if refused(slug, seed):
            raise ParametricError(422, message)
        return dataclasses.replace(_instance(), slug=slug, seed=seed)

    monkeypatch.setattr(pc, "instance", instance)
    return asked


def test_a_batch_makes_a_refused_variation_with_another_seed(monkeypatch, pc, caplog):
    reqs = [("a/tin", {"seed": 236}), ("a/butter", {"seed": 237, "preset": "tub"}), ("a/butter", {"seed": 238})]
    _refusing(monkeypatch, pc, lambda slug, seed: seed == 237)
    with pytest.raises(ParametricError, match="1 of 3 requests failed: #2 a/butter"):
        pc.instances(reqs)                                                           # the default: as before
    with caplog.at_level("WARNING", logger="generator_jukebox.client"):
        made = pc.instances(reqs, on_error="reseed")
    assert [i.slug for i in made] == ["a/tin", "a/butter", "a/butter"]               # in order, none missing
    assert made[0].seed == 236 and made[2].seed == 238
    assert made[1].seed not in (236, 237, 238) and 1 <= made[1].seed <= 2147483647   # not a copy of its neighbour
    (line,) = [r.getMessage() for r in caplog.records]
    assert "a/butter (tub): no valid variation at seed 237" in line and str(made[1].seed) in line and "depth" in line
    assert [i.seed for i in pc.instances(reqs, on_error="reseed")] == [i.seed for i in made]       # reproducible
    _refusing(monkeypatch, pc, lambda slug, seed: False)
    assert [i.seed for i in pc.instances(reqs, on_error="reseed")] == [236, 237, 238]      # nothing refused: untouched


def test_reseeding_gives_up_after_a_few_seeds_and_never_hides_a_wrong_request(monkeypatch, pc):
    asked = _refusing(monkeypatch, pc, lambda slug, seed: True)
    with pytest.raises(ParametricError, match="No valid variation found"):
        pc.instances([("a/butter", {"seed": 1})], on_error="reseed")
    assert len(asked) == 6 and len(set(asked)) == 6                                  # its own seed, then 5 others
    asked = _refusing(monkeypatch, pc, lambda slug, seed: True, "height = 0.52 is outside [0.6, 3]")
    with pytest.raises(ParametricError, match="height = 0.52"):
        pc.instances([("a/wardrobe", {"seed": 1})], on_error="reseed")
    assert len(asked) == 1                                                           # another seed cannot help
    with pytest.raises(ValueError, match="on_error"):
        pc.instances([], on_error="skip")


def test_a_reseeded_object_keeps_everything_else_asked_for(monkeypatch, pc):
    sent = []

    def request(method, path, body=None, extra_headers=None, with_id=False, **_):
        sent.append((body, extra_headers))
        if len(sent) == 1:
            raise ParametricError(422, "No valid variation found")
        d = _instance()
        return {"instance": {**dataclasses.asdict(d), "dimensions": dataclasses.asdict(d.dimensions),
                             "seed": body["seed"]}}, "r1"

    monkeypatch.setattr(pc, "_request", request)
    (made,) = pc.instances([("a/b", {"preset": "tub", "seed": 237, "jitter": 0.1, "mass": 0.4, "wanted": "butter",
                                     "role": "object"})], on_error="reseed")
    (first, first_headers), (second, second_headers) = sent
    assert first.pop("seed") == 237 and second.pop("seed") == made.seed != 237
    assert first == second and first_headers == second_headers                       # only the seed changed
    assert made.mass == 0.4 and made.intent == {"wanted": "butter", "role": "object"}


def test_a_refused_object_with_no_seed_is_asked_for_again_without_one(monkeypatch, pc):
    asked = _refusing(monkeypatch, pc, lambda slug, seed: len(asked) < 3)            # the service draws each seed
    pc.instances([("a/butter", {})], on_error="reseed")
    assert asked == [("a/butter", None)] * 3


OTHER_URL = "https://api.generator.test.example.com/v1/jukebox"


def test_the_default_service_is_production_and_another_one_is_named():
    assert client_module.DEFAULT_BASE_URL == "https://api.generator.physicl.ai/v1/jukebox"
    assert client_module.environment(client_module.DEFAULT_BASE_URL + "/") == "production"
    assert client_module.environment(OTHER_URL) == "test"
    assert client_module.environment("http://localhost:8787/v1/jukebox") == "other"
    assert client_module.token_app(client_module.DEFAULT_BASE_URL) == client_module.TOKEN_APP_URL
    assert OTHER_URL in client_module.token_app(OTHER_URL + "/")
    assert "PHYSICL_API_URL" in client_module.KEY_HELP                 # how to reach another deployment is in the help


def test_another_service_is_one_variable_away(monkeypatch):
    monkeypatch.setenv("PHYSICL_API_URL", OTHER_URL)
    pc = client_module.Client(api_key="ak_x", check_server=False)
    assert pc.base_url == OTHER_URL


def test_a_refused_usd_value_moves_onto_the_step_grid_counted_from_the_parameters_minimum():
    """The service snaps a value to its step counted from the parameter's minimum, then checks it against a limit
    that may depend on other parameters and sit off that grid (a tetrapak's finThickness: min 1.2 mm, step 0.1 mm,
    limit 1.508 mm). The value is moved to the first grid step inside the range, not onto the limit itself, which
    snaps back outside."""
    from generator_jukebox.client import ParametricError
    from generator_jukebox.place import _clamp_out_of_range

    err = ParametricError(422, "finThickness = 0.0015 is outside [0.001508, 0.003]",
                          [{"param": "finThickness", "message": "finThickness = 0.0015 is outside [0.001508, 0.003]"}])
    fixed = _clamp_out_of_range({"finThickness": 0.0015}, err, {"finThickness": (0.0001, 0.0012)})
    assert fixed["finThickness"][1] == pytest.approx(0.0016)
    high = ParametricError(422, "gussetDrop = 0.0105 is outside [0, 0.01026]")      # a caliper: limit above, step 0.5 mm
    assert _clamp_out_of_range({"gussetDrop": 0.0105}, high, {"gussetDrop": (0.0005, 0.0)})["gussetDrop"][1] \
        == pytest.approx(0.010)


def test_objects_reads_the_review_status_and_filters_on_one_or_several(pc, monkeypatch):
    sent = []

    def request(method, path, *, query=None, **_):
        sent.append(query)
        return {"objects": [{"slug": "a/b", "title": "B", "category": "a", "version": "1", "status": "ready"},
                            {"slug": "a/c", "title": "C", "category": "a", "version": "1"}]}

    monkeypatch.setattr(pc, "_request", request)
    got = pc.objects(status="ready")
    assert [o.status for o in got] == ["ready", None] and sent[-1] == {"status": "ready"}
    pc.objects(status=("ready", "beta"))
    assert sent[-1] == {"status": "ready,beta"}
    pc.objects()                                          # by default: the generators reviewed as ready only
    assert sent[-1] == {"status": "ready"}
    pc.objects(status=None)                               # every generator, whatever its status
    assert sent[-1] == {}
    pc.families()
    assert sent[-1] == {"status": "ready"}
    pc.families(status=None)
    assert sent[-1] == {}
