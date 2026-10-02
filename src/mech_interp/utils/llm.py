"""OpenAI calls for prompt generation, LLM judging and embeddings: logged, cached, retried, parallel."""

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from openai import OpenAI
from tqdm import tqdm

from mech_interp.utils.models import load_env


class LLM:
    """JSON-mode chat client.

    Every request and raw response is appended to `log_path` (JSONL). The log doubles as a cache:
    an identical request on a rerun is answered from it instead of hitting the API.
    """

    def __init__(self, model, log_path, reasoning_effort=None, max_retries=5):
        load_env()
        self.client = OpenAI()
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_retries = max_retries
        self.log_path = log_path
        self._lock = threading.Lock()
        self._cache = {}
        if os.path.exists(log_path):
            with open(log_path) as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:  # a line cut short by a crash mid-write
                        continue
                    self._cache[row["key"]] = row["response"]

    def _key(self, system, user):
        blob = json.dumps([self.model, self.reasoning_effort, system, user])
        return hashlib.sha256(blob.encode()).hexdigest()

    def chat_json(self, system, user, tag=None):
        """Return the parsed JSON object the model replies with."""
        key = self._key(system, user)
        if key in self._cache:
            return json.loads(self._cache[key])

        kwargs = {} if self.reasoning_effort is None else {"reasoning_effort": self.reasoning_effort}
        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    response_format={"type": "json_object"},
                    **kwargs,
                )
                raw = resp.choices[0].message.content
                parsed = json.loads(raw)
                break
            except Exception as e:  # rate limits, timeouts, malformed JSON
                if attempt == self.max_retries - 1:
                    raise
                print(f"[llm] retry {attempt + 1} after {type(e).__name__}: {str(e)[:200]}", flush=True)
                time.sleep(2 ** attempt)

        line = json.dumps({"key": key, "tag": tag, "model": self.model, "system": system,
                           "user": user, "response": raw}) + "\n"
        with self._lock:
            self._cache[key] = raw
            for attempt in range(self.max_retries):
                try:  # the shared filesystem occasionally refuses a write (BlockingIOError)
                    with open(self.log_path, "a") as f:
                        f.write(line)
                    break
                except OSError:
                    if attempt == self.max_retries - 1:
                        raise
                    time.sleep(1 + attempt)
        return parsed


def parallel_map(fn, items, workers=8, desc="llm"):
    """Run fn over items in a thread pool (API calls are IO-bound); results keep the input order."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(tqdm(pool.map(fn, items), total=len(items), desc=desc))


def embed(texts, model="text-embedding-3-small", batch_size=256):
    """Unit-norm embeddings, shape [n, d], float32."""
    load_env()
    client = OpenAI()
    out = []
    for i in range(0, len(texts), batch_size):
        resp = client.embeddings.create(model=model, input=texts[i:i + batch_size])
        out.extend(d.embedding for d in resp.data)
    emb = np.asarray(out, dtype=np.float32)
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)
