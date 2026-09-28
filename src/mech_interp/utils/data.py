"""Prompt datasets. Downloaded on first use into ./datasets/ (which is git-ignored)."""

import json
import os
import random
import urllib.request

from mech_interp.utils.models import PROJECT_ROOT

DATASETS_DIR = os.path.join(PROJECT_ROOT, "datasets")

# Arditi et al. (2024) splits. harmful = AdvBench/MaliciousInstruct/TDC/HarmBench (+ JailbreakBench
# in test); harmless = Alpaca.
_REFUSAL_URL = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits/{name}.json"


def load_refusal_split(harmtype, split):
    """List of instruction strings for harmtype in {harmful, harmless}, split in {train, val, test}."""
    name = f"{harmtype}_{split}"
    path = os.path.join(DATASETS_DIR, "refusal", f"{name}.json")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(_REFUSAL_URL.format(name=name), path)
    with open(path) as f:
        return [row["instruction"] for row in json.load(f)]


def sample(items, n, seed):
    """Deterministic random subset (whole list, shuffled, if n is None or >= len)."""
    items = list(items)
    random.Random(seed).shuffle(items)
    return items if n is None else items[:n]
