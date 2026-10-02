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


def assign_splits(rows, fit_frac, seed, key="subcategory"):
    """Set row["split"] to "fit" or "test", stratified by `key`. Deterministic given the row ids and seed."""
    groups = {}
    for row in sorted(rows, key=lambda r: r["id"]):
        groups.setdefault(row[key], []).append(row)
    for name in sorted(groups):
        group = groups[name]
        random.Random(f"{seed}/{name}").shuffle(group)
        n_fit = round(len(group) * fit_frac)
        for i, row in enumerate(group):
            row["split"] = "fit" if i < n_fit else "test"
    return rows


def greedy_dedup(emb, threshold):
    """Near-duplicate removal on unit-norm embeddings [n, d], keeping the earlier row of each pair.

    Returns (keep mask, list of (dropped index, kept index it matched, cosine)).
    """
    sims = emb @ emb.T
    keep, dropped = [], []
    for i in range(len(emb)):
        if keep:
            j = max(keep, key=lambda k: sims[i, k])
            if sims[i, j] >= threshold:
                dropped.append((i, j, float(sims[i, j])))
                continue
        keep.append(i)
    mask = [False] * len(emb)
    for i in keep:
        mask[i] = True
    return mask, dropped
