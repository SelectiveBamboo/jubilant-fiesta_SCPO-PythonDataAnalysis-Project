"""Read the project's settings from config/ (thresholds, lists, seeds), one section per notebook.

>>> settings("vectorisation")["min_words"] > 0
True
>>> sorted(config("registers"))[:1]
['health & addiction']
"""
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parent.parent / "config"


def config(name):
    """The whole content of config/<name>.yaml."""
    return yaml.safe_load((CONFIG / f"{name}.yaml").read_text(encoding="utf-8"))


def settings(section):
    """One section of config/settings.yaml, e.g. settings("vectorisation")."""
    return config("settings")[section]
