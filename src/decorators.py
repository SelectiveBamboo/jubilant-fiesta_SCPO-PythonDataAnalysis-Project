"""Small decorators shared by the notebooks.

The doctests run offline::

    python -m doctest -v src/decorators.py
"""
import functools
import time


def timer(func):
    """Measure how long ``func`` takes: print it, and keep it in ``func.last_duration`` (seconds).

    The result (or the exception) of ``func`` is passed through untouched; the duration is
    reported in both cases.

    >>> @timer
    ... def add(a, b):
    ...     return a + b
    >>> add(1, 2)  # doctest: +ELLIPSIS
    add took ...s
    3
    >>> add.__name__
    'add'

    The measure covers the whole call:

    >>> @timer
    ... def nap():
    ...     time.sleep(0.05)
    >>> nap()  # doctest: +ELLIPSIS
    nap took ...s
    >>> nap.last_duration >= 0.05
    True

    It is also recorded when the function fails:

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
