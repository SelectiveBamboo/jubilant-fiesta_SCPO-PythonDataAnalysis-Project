"""Commercial names of the apps, from their store titles (used by notebooks 05 and 06).

An app's **brand** is the part of its store title before the separator; with two titles (Play Store and
App Store), the shorter one:

>>> brand("Freedom: App & Website Blocker", "Freedom: Screen Time Control")
'Freedom'
>>> brand("Opal Screen Time Limit & Timer", "Opal: Screen Time Control")
'Opal'
>>> brand("one sec | app blocker, focus", "")
'one sec'
>>> brand("StayFree - Screen Time", None)
'StayFree'

``brand_pattern`` finds the brand written as a name (as in the title, or in upper case), not the same
word used in lower case as a common word:

>>> rx = brand_pattern("Limit")
>>> bool(rx.search("Limit helps you")), bool(rx.search("set a daily limit")), bool(rx.search("LIMIT PRO"))
(True, False, True)
>>> brand_pattern("Stay Focused").sub("_", "Stay Focused keeps you focused")
'_ keeps you focused'
"""
import re

SEPARATOR = re.compile(r"\s*[:|]\s*|\s+[-–—]\s+")


def brand(*titles):
    """Commercial name of an app: the part of each store title before the separator, the shorter one."""
    names = [SEPARATOR.split(t)[0].strip() for t in titles if isinstance(t, str) and t.strip()]
    return min(names, key=len)


def brand_pattern(name):
    """Regular expression of the brand written as a name (as in the title, or upper case)."""
    words = name.split()
    forms = [r"\s+".join(map(re.escape, words)), r"\s+".join(re.escape(w.upper()) for w in words)]
    return re.compile(r"(?<![A-Za-z])(?:" + "|".join(forms) + r")(?![a-z])")
