"""Decorators for collecting and processing the DSCT data.

Collection (stack them in this order, outermost first)::

    @record_manifest(MANIFEST)      # log a row when a raw file is really written
    @cache_to_disk(path_fn)         # raw file exists -> read it back, never call, never overwrite
    @polite(1.0)                    # pause after each real call (cache hits never wait)
    @retry(3, 1.0, (429, 503))      # transient HTTP errors -> exponential backoff
    def fetch(app_key, app_id): ...

Processing: ``@timer`` (duration of a step), ``@cache_result`` (cache an expensive result,
e.g. lemmatisation, in data/interim/, which git ignores), ``@seeded`` (reproducible random
runs), ``@save_figure`` (save the returned figure under outputs/figures/).

Every doctest runs offline::

    python -m doctest -v src/utils_decorators.py
"""
import csv
import functools
import hashlib
import json
import os
import pickle
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INTERIM = ROOT / "data" / "interim"
MANIFEST_COLUMNS = ["store", "app_key", "file", "sha256", "collected_at", "source_url_or_call"]


# --------------------------------------------------------------------------- cache_to_disk
def _write_new(path, data):
    """Write ``data`` as JSON to ``path``, which must not exist; return the text written.

    Written to a temporary file, then hard-linked into place: the link fails with
    ``FileExistsError`` if ``path`` appeared meanwhile, and a crash never leaves half a file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=1, default=str)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.link(tmp, path)
    finally:
        os.unlink(tmp)
    return text


def cache_to_disk(path_fn):
    """Keep a function's JSON result in a file that is never overwritten.

    ``path_fn`` gets the function's arguments and returns the target path. If the file exists it
    is read and returned, and the function is not called; otherwise the function is called, its
    result written, then returned (as read back, so both cases give identical data).

    >>> import tempfile, pathlib, shutil
    >>> tmp = pathlib.Path(tempfile.mkdtemp())
    >>> calls = []
    >>> @cache_to_disk(lambda key: tmp / f"{key}.json")
    ... def fetch(key):
    ...     calls.append(key)
    ...     return {"key": key}
    >>> fetch("a"), fetch("a")
    ({'key': 'a'}, {'key': 'a'})
    >>> calls                          # second call served from disk
    ['a']

    The file on disk always wins, it is never rewritten:

    >>> (tmp / "a.json").write_text('{"edited": true}')
    16
    >>> fetch("a"), calls
    ({'edited': True}, ['a'])

    Not even when it appears while the function runs:

    >>> @cache_to_disk(lambda: tmp / "race.json")
    ... def racy():
    ...     (tmp / "race.json").write_text("{}")
    ...     return {"mine": 1}
    >>> racy()  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    FileExistsError
    >>> (tmp / "race.json").read_text()
    '{}'
    >>> shutil.rmtree(tmp)
    """
    def decorator(func):
        hooks = []  # called as hook(path, args, kwargs) after a file is really written

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            path = Path(path_fn(*args, **kwargs))
            if path.exists():
                return json.loads(path.read_text(encoding="utf-8"))
            text = _write_new(path, func(*args, **kwargs))
            for hook in hooks:
                hook(path, args, kwargs)
            return json.loads(text)

        wrapper._on_write = hooks
        return wrapper
    return decorator


# --------------------------------------------------------------------------- polite
def polite(seconds):
    """Pause ``seconds`` after each call, failed calls included.

    >>> @polite(0.05)
    ... def hello():
    ...     return "hi"
    >>> start = time.perf_counter()
    >>> hello()
    'hi'
    >>> time.perf_counter() - start >= 0.05
    True
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            finally:
                time.sleep(seconds)
        return wrapper
    return decorator


# --------------------------------------------------------------------------- retry
def _status(exc):
    """HTTP status carried by an exception, whatever the library.

    Reads ``status_code`` / ``status`` / ``code`` (urllib), ``exc.response.status_code``
    (requests), and lastly a "Status code 503" in the message: google-play-scraper only puts it there.

    >>> class E(Exception): status_code = 429
    >>> _status(E()), _status(ValueError("Status code 503 returned.")), _status(ValueError("boom"))
    (429, 503, None)
    """
    for attr in ("status_code", "status", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    value = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(value, int):
        return value
    match = re.search(r"[Ss]tatus code (\d{3})", str(exc))
    return int(match.group(1)) if match else None


def retry(max_retries=3, backoff_base=1.0, on_status=(429, 500, 502, 503, 504)):
    """Retry on HTTP errors whose status is in ``on_status``, with exponential backoff.

    ``max_retries`` retries after the first attempt; retry ``n`` (from 0) waits
    ``backoff_base * 2**n`` seconds. Then the last error is raised. Errors without a status, or
    with a status not listed, are raised at once.

    >>> class HTTPError(Exception):
    ...     def __init__(self, status): self.status_code = status
    >>> calls = []
    >>> @retry(max_retries=2, backoff_base=0, on_status=(503,))
    ... def flaky():
    ...     calls.append(1)
    ...     if len(calls) < 3:
    ...         raise HTTPError(503)
    ...     return "ok"
    >>> flaky(), len(calls)
    ('ok', 3)

    >>> @retry(max_retries=1, backoff_base=0, on_status=(503,))
    ... def down():
    ...     raise HTTPError(503)
    >>> down()  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    HTTPError: 503

    >>> calls.clear()
    >>> @retry(max_retries=5, backoff_base=0, on_status=(503,))
    ... def missing():
    ...     calls.append(1)
    ...     raise HTTPError(404)
    >>> missing()  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    HTTPError: 404
    >>> len(calls)                     # 404 is not retried
    1

    The waits double (sleep is replaced so the doctest stays instant):

    >>> slept, real_sleep = [], time.sleep
    >>> time.sleep = slept.append
    >>> @retry(max_retries=3, backoff_base=0.5, on_status=(503,))
    ... def always_down():
    ...     raise HTTPError(503)
    >>> try:
    ...     always_down()
    ... except HTTPError:
    ...     pass
    >>> time.sleep = real_sleep
    >>> slept
    [0.5, 1.0, 2.0]
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    if attempt == max_retries or _status(exc) not in on_status:
                        raise
                    time.sleep(backoff_base * 2 ** attempt)
        return wrapper
    return decorator


# --------------------------------------------------------------------------- record_manifest
def record_manifest(manifest_path, source=None):
    """After a raw file is written, append a row to the manifest CSV.

    Columns: store, app_key, file, sha256, collected_at (UTC, ISO 8601), source_url_or_call.
    ``store`` is the file's folder, ``app_key`` its stem, ``file`` its path relative to the
    manifest. It wraps a :func:`cache_to_disk` function, so a row is added only when a file is
    really written, never on a cache hit. ``source(*args, **kwargs)`` may give the URL or call to
    record; by default the call itself is recorded.

    >>> import tempfile, pathlib, shutil
    >>> tmp = pathlib.Path(tempfile.mkdtemp())
    >>> manifest = tmp / "manifest.csv"
    >>> @record_manifest(manifest)
    ... @cache_to_disk(lambda key: tmp / "play_store" / f"{key}.json")
    ... def fetch(key):
    ...     return {"key": key}
    >>> _ = fetch("a")
    >>> _ = fetch("a")                 # cache hit: no second row
    >>> rows = list(csv.DictReader(manifest.open()))
    >>> len(rows)
    1
    >>> {k: rows[0][k] for k in ("store", "app_key", "file", "source_url_or_call")}
    {'store': 'play_store', 'app_key': 'a', 'file': 'play_store/a.json', 'source_url_or_call': "fetch('a')"}
    >>> rows[0]["sha256"] == hashlib.sha256((tmp / "play_store" / "a.json").read_bytes()).hexdigest()
    True
    >>> datetime.fromisoformat(rows[0]["collected_at"]).tzinfo is not None
    True
    >>> shutil.rmtree(tmp)

    >>> record_manifest("m.csv")(lambda: None)
    Traceback (most recent call last):
    TypeError: record_manifest must wrap a @cache_to_disk function
    """
    manifest_path = Path(manifest_path)

    def decorator(func):
        hooks = getattr(func, "_on_write", None)
        if hooks is None:
            raise TypeError("record_manifest must wrap a @cache_to_disk function")

        def hook(path, args, kwargs):
            if source is not None:
                origin = source(*args, **kwargs)
            else:
                shown = [repr(a) for a in args] + [f"{k}={v!r}" for k, v in kwargs.items()]
                origin = f"{func.__name__}({', '.join(shown)})"
            try:
                rel = path.relative_to(manifest_path.parent).as_posix()
            except ValueError:
                rel = str(path)
            row = {"store": path.parent.name, "app_key": path.stem, "file": rel,
                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "source_url_or_call": origin}
            new = not manifest_path.exists() or manifest_path.stat().st_size == 0
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            with manifest_path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
                if new:
                    writer.writeheader()
                writer.writerow(row)

        hooks.append(hook)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
        return wrapper
    return decorator


# --------------------------------------------------------------------------- timer
def timer(func):
    """Print how long ``func`` took and keep it in ``func.last_duration`` (seconds).

    >>> @timer
    ... def nap():
    ...     time.sleep(0.05)
    ...     return "done"
    >>> nap()  # doctest: +ELLIPSIS
    nap took ...s
    'done'
    >>> nap.last_duration >= 0.05, nap.__name__
    (True, 'nap')

    Measured even when the function fails:

    >>> @timer
    ... def boom():
    ...     raise ValueError("no")
    >>> boom()  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    ValueError: no
    >>> boom.last_duration is not None
    True
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            wrapper.last_duration = time.perf_counter() - start
            print(f"{func.__name__} took {wrapper.last_duration:.3f}s")

    wrapper.last_duration = None
    return wrapper


# --------------------------------------------------------------------------- cache_result
def _args_key(args, kwargs):
    """Short fingerprint of the arguments; pandas objects are hashed by content."""
    def norm(x):
        try:
            import pandas as pd
            if isinstance(x, (pd.DataFrame, pd.Series)):
                labels = x.columns if isinstance(x, pd.DataFrame) else [x.name]
                return ("pandas", list(map(str, labels)),
                        pd.util.hash_pandas_object(x, index=True).values.tobytes())
        except ImportError:
            pass
        return x
    blob = pickle.dumps(([norm(a) for a in args], sorted((k, norm(v)) for k, v in kwargs.items())))
    return hashlib.sha256(blob).hexdigest()[:16]


def cache_result(name, fmt="pickle", directory=None):
    """Cache an expensive step's result on disk (default: data/interim/, ignored by git).

    The file is ``<name>-<fingerprint of the arguments>.pkl`` (or ``.parquet``): same inputs,
    result read back from disk; different inputs, new computation. ``fmt="parquet"`` is for
    DataFrames and needs pyarrow. Delete the file (or the folder) to force a recomputation.

    >>> import tempfile, pathlib, shutil
    >>> tmp = pathlib.Path(tempfile.mkdtemp())
    >>> calls = []
    >>> @cache_result("lemmas", directory=tmp)
    ... def lemmatise(words):
    ...     calls.append(words)
    ...     return [w.rstrip("s") for w in words]
    >>> lemmatise(["apps", "limits"]), lemmatise(["apps", "limits"])
    (['app', 'limit'], ['app', 'limit'])
    >>> len(calls)                     # second call read from disk
    1
    >>> _ = lemmatise(["blocks"])      # other input: computed
    >>> len(calls), len(list(tmp.glob("lemmas-*.pkl")))
    (2, 2)

    DataFrames are recognised by content:

    >>> import pandas as pd
    >>> @cache_result("upper", directory=tmp)
    ... def upper(df):
    ...     calls.append("df")
    ...     return df.assign(t=df.t.str.upper())
    >>> upper(pd.DataFrame({"t": ["a"]})).t.tolist(), upper(pd.DataFrame({"t": ["a"]})).t.tolist()
    (['A'], ['A'])
    >>> calls.count("df")
    1
    >>> shutil.rmtree(tmp)
    """
    if fmt not in ("pickle", "parquet"):
        raise ValueError("fmt must be 'pickle' or 'parquet'")
    ext = "pkl" if fmt == "pickle" else "parquet"

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            folder = Path(directory) if directory is not None else INTERIM
            path = folder / f"{name}-{_args_key(args, kwargs)}.{ext}"
            if path.exists():
                if fmt == "pickle":
                    return pickle.loads(path.read_bytes())
                import pandas as pd
                return pd.read_parquet(path)
            result = func(*args, **kwargs)
            folder.mkdir(parents=True, exist_ok=True)
            if fmt == "pickle":
                path.write_bytes(pickle.dumps(result))
            else:
                result.to_parquet(path)
            return result
        return wrapper
    return decorator


# --------------------------------------------------------------------------- seeded
def seeded(seed_arg="seed"):
    """Seed ``random`` and ``numpy`` with the value of the function's ``seed_arg`` argument.

    The seed is read from the call (positional or keyword), or from the default in the
    signature; a run is then reproducible from its arguments alone.

    >>> import random
    >>> import numpy as np
    >>> @seeded()
    ... def draw(n, seed=0):
    ...     return random.random(), float(np.random.rand())
    >>> draw(1, seed=42) == draw(1, 42)
    True
    >>> draw(1, seed=1) == draw(1, seed=2)
    False
    >>> draw(1) == draw(1, seed=0)                 # default of the signature
    True
    >>> @seeded("random_state")
    ... def other(random_state):
    ...     return random.randint(0, 10**6)
    >>> other(7) == other(random_state=7)
    True
    """
    def decorator(func):
        import inspect
        sig = inspect.signature(func)
        if seed_arg not in sig.parameters:
            raise TypeError(f"{func.__name__} has no argument {seed_arg!r}")

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            import random
            import numpy as np
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            seed = bound.arguments[seed_arg]
            random.seed(seed)
            np.random.seed(seed)
            return func(*args, **kwargs)
        return wrapper
    return decorator


# --------------------------------------------------------------------------- save_figure
def save_figure(name, subdir="exploration", directory=None):
    """Save the figure the function returns to outputs/figures/<subdir>/<name>.png (dpi 200).

    The figure is returned unchanged, so it still displays in the notebook. ``directory``
    replaces outputs/figures (used by the tests).

    >>> import tempfile, pathlib, shutil
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> tmp = pathlib.Path(tempfile.mkdtemp())
    >>> @save_figure("line", directory=tmp)
    ... def plot():
    ...     fig, ax = plt.subplots()
    ...     ax.plot([0, 1])
    ...     return fig
    >>> fig = plot()
    >>> type(fig).__name__, (tmp / "exploration" / "line.png").exists()
    ('Figure', True)
    >>> plt.close(fig); shutil.rmtree(tmp)
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            fig = func(*args, **kwargs)
            folder = (Path(directory) if directory is not None else ROOT / "outputs" / "figures") / subdir
            folder.mkdir(parents=True, exist_ok=True)
            fig.savefig(folder / f"{name}.png", dpi=200, bbox_inches="tight")
            return fig
        return wrapper
    return decorator
