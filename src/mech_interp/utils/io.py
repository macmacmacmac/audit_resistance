"""Run directories, artifact saving and markdown reports."""

import json
import os
import subprocess
from datetime import datetime

from mech_interp.utils.models import PROJECT_ROOT

# Run artifacts always go to the main checkout's results/, also when the code runs from a git worktree
# under .claude/worktrees/, so every experiment's outputs end up in one place.
RESULTS_DIR = os.path.join(PROJECT_ROOT.split(os.sep + os.path.join(".claude", "worktrees") + os.sep)[0], "results")


def make_run_dir(name, root=RESULTS_DIR):
    """results/<name>_<YYYYmmdd-HHMMSS>/"""
    path = os.path.join(root, f"{name}_{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(path, exist_ok=True)
    return path


def git_commit():
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True
        ).stdout.strip() or "unknown"
    except FileNotFoundError:  # git isn't on PATH on compute nodes unless module-loaded
        return "unknown"


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def save_jsonl(rows, path):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


class Report:
    """Accumulates a markdown report; echoes each section to stdout so slurm logs show progress."""

    def __init__(self, title):
        self.lines = [f"# {title}", ""]

    def add(self, text=""):
        self.lines.append(text)
        print(text, flush=True)

    def section(self, title):
        self.add(f"\n## {title}\n")

    def table(self, headers, rows):
        self.add()
        self.add("| " + " | ".join(headers) + " |")
        self.add("|" + "|".join("---" for _ in headers) + "|")
        for row in rows:
            self.add("| " + " | ".join(str(c) for c in row) + " |")
        self.add()

    def write(self, path):
        with open(path, "w") as f:
            f.write("\n".join(self.lines) + "\n")
