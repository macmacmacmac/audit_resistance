"""Project root and API-key loading, kept free of torch/transformers so API-only scripts stay light
(they can run on a login node without importing the ML stack)."""

import os

from dotenv import load_dotenv

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def load_env():
    """Load API keys (HF_TOKEN, OPENAI_API_KEY) from the project's .env.

    The .env is not tracked, so a worktree under .claude/worktrees/ has none; fall back to the main checkout's.
    """
    main_root = PROJECT_ROOT.split(os.sep + os.path.join(".claude", "worktrees") + os.sep)[0]
    for root in (PROJECT_ROOT, main_root):
        if os.path.exists(os.path.join(root, ".env")):
            load_dotenv(os.path.join(root, ".env"))
            return
