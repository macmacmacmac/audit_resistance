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
                usage = _usage(resp.usage)
                break
            except Exception as e:  # rate limits, timeouts, malformed JSON
                if attempt == self.max_retries - 1:
                    raise
                print(f"[llm] retry {attempt + 1} after {type(e).__name__}: {str(e)[:200]}", flush=True)
                time.sleep(2 ** attempt)

        self._append(key, tag, system, user, raw, usage)
        return parsed

    def _append(self, key, tag, system, user, raw, usage, batch=False):
        line = json.dumps({"key": key, "tag": tag, "model": self.model, "system": system, "user": user,
                           "response": raw, "usage": usage, "batch": batch}) + "\n"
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

    def batch_chat_json(self, requests, state_path, poll_seconds=60, chunk_size=8000, max_inflight=2,
                        fallback_workers=12, submit=True, stall_frac=0.97, stall_minutes=15):
        """Like `chat_json` for many requests, via the OpenAI Batch API (half price, asynchronous).

        `requests` is a list of (system, user, tag). Requests already in the cache are not resent. Requests are
        submitted in chunks, at most `max_inflight` batches at a time: OpenAI caps the tokens a model may have
        enqueued across all batches, and a batch over the cap fails at once (`token_limit_exceeded`); such a
        batch's requests are simply resubmitted later. Batch ids are recorded in `state_path`, so an interrupted
        call resumes polling the same batches instead of paying twice. Requests a batch could not answer fall
        back to parallel synchronous calls. Blocks until done; returns parsed JSON objects in input order (None
        for a request whose response could not be parsed).
        """
        keys = [self._key(s, u) for s, u, _ in requests]
        todo = {}
        for k, req in zip(keys, requests):
            if k not in self._cache:
                todo.setdefault(k, req)
        state = json.load(open(state_path)) if os.path.exists(state_path) else {"batches": []}
        save = lambda: json.dump(state, open(state_path, "w"))
        live = [b for b in state["batches"] if not b["collected"]]
        in_flight = {k for b in live for k in b["keys"]}
        queue = [k for k in todo if k not in in_flight]
        fallback = set()
        if not submit:  # only collect batches already in flight; everything else goes out synchronously
            fallback.update(queue)
            queue = []

        def submit_chunk(chunk):
            lines = []
            for k in chunk:
                system, user, _ = todo[k]
                body = {"model": self.model, "response_format": {"type": "json_object"},
                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
                if self.reasoning_effort is not None:
                    body["reasoning_effort"] = self.reasoning_effort
                lines.append(json.dumps({"custom_id": k, "method": "POST", "url": "/v1/chat/completions", "body": body}))
            path = f"{state_path}.input{len(state['batches'])}.jsonl"
            with open(path, "w") as f:
                f.write("\n".join(lines) + "\n")
            with open(path, "rb") as f:
                file = self.client.files.create(file=f, purpose="batch")
            batch = self.client.batches.create(input_file_id=file.id, endpoint="/v1/chat/completions",
                                               completion_window="24h")
            b = {"id": batch.id, "keys": chunk, "collected": False}
            state["batches"].append(b)
            save()
            print(f"[batch] submitted {batch.id} with {len(chunk)} requests ({len(queue)} still queued)", flush=True)
            return b

        while queue or live:
            while queue and len(live) < max_inflight:
                chunk, queue[:] = queue[:chunk_size], queue[chunk_size:]
                live.append(submit_chunk(chunk))
            if live:
                time.sleep(poll_seconds)
            for b in list(live):
                batch = self.client.batches.retrieve(b["id"])
                if batch.status not in ("completed", "failed", "expired", "cancelled"):
                    counts = batch.request_counts
                    print(f"[batch] {b['id']} {batch.status}: {counts.completed if counts else '?'}/"
                          f"{counts.total if counts else '?'} done", flush=True)
                    # OpenAI batches sometimes sit on their last few requests for hours. Once nearly done and
                    # stalled, cancel: the answered requests are still returned, the rest fall back to direct calls.
                    if counts and counts.total and batch.status == "in_progress":
                        if counts.completed != b.get("last_completed"):
                            b["last_completed"], b["last_progress"] = counts.completed, time.time()
                        elif (counts.completed >= stall_frac * counts.total
                              and time.time() - b.get("last_progress", time.time()) > stall_minutes * 60):
                            print(f"[batch] {b['id']} stalled at {counts.completed}/{counts.total} for "
                                  f"{stall_minutes} min; cancelling and collecting what finished", flush=True)
                            self.client.batches.cancel(b["id"])
                    continue
                n_ok = 0
                if batch.output_file_id:
                    for line in self.client.files.content(batch.output_file_id).text.splitlines():
                        row = json.loads(line)
                        k = row["custom_id"]
                        if k not in todo or row.get("error") or row["response"]["status_code"] != 200:
                            continue
                        body = row["response"]["body"]
                        system, user, tag = todo[k]
                        self._append(k, tag, system, user, body["choices"][0]["message"]["content"],
                                     body.get("usage"), batch=True)
                        n_ok += 1
                missing = [k for k in b["keys"] if k not in self._cache]
                codes = [e.code for e in (batch.errors.data if batch.errors and batch.errors.data else [])]
                if batch.status == "failed" and "token_limit_exceeded" in codes and submit:
                    queue.extend(missing)  # over the enqueued-token cap: resubmit once others finish
                    print(f"[batch] {b['id']} rejected (enqueued-token cap); {len(missing)} requests requeued", flush=True)
                else:
                    fallback.update(missing)
                    print(f"[batch] {b['id']} {batch.status}: {n_ok} answered, {len(missing)} to synchronous fallback", flush=True)
                b["collected"] = True
                live.remove(b)
                save()

        fallback = [k for k in fallback if k not in self._cache]
        if fallback:
            def one(k):
                try:
                    self.chat_json(*todo[k])
                except Exception as e:
                    print(f"[batch] fallback failed for {todo[k][2]}: {type(e).__name__}", flush=True)
            parallel_map(one, fallback, fallback_workers, "fallback")

        out = []
        for k, (system, user, tag) in zip(keys, requests):
            try:
                out.append(json.loads(self._cache[k]))
            except Exception as e:  # missing or malformed: one bad response shouldn't sink a 40k-request run
                print(f"[batch] unusable response for {tag}: {type(e).__name__}", flush=True)
                out.append(None)
        return out


def _usage(usage):
    """Token counts from an OpenAI usage object, including hidden reasoning tokens when reported."""
    if usage is None:
        return None
    out = {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens}
    details = getattr(usage, "completion_tokens_details", None)
    if details is not None and getattr(details, "reasoning_tokens", None) is not None:
        out["reasoning_tokens"] = details.reasoning_tokens
    return out


# USD per 1M tokens (input, output), standard tier; the Batch API is half price. From third-party price
# trackers on 2026-10-03; update if OpenAI's prices change.
PRICES = {"gpt-5.5": (5.00, 30.00), "gpt-4o-mini": (0.15, 0.60), "gpt-4.1-mini": (0.40, 1.60)}


def spend(log_paths):
    """Dollar cost of the logged calls that recorded usage: {model: (n_calls, usd)}.

    Reasoning tokens are counted inside completion_tokens, so they are billed as output.
    """
    out = {}
    for log_path in [log_paths] if isinstance(log_paths, str) else log_paths:
        if not os.path.exists(log_path):
            continue
        with open(log_path) as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                usage = row.get("usage")
                base = next((m for m in PRICES if row["model"].startswith(m)), None)
                if not usage or base is None:
                    continue
                p_in, p_out = PRICES[base]
                usd = (usage["prompt_tokens"] * p_in + usage["completion_tokens"] * p_out) / 1e6
                if row.get("batch"):
                    usd /= 2
                n, total = out.get(row["model"], (0, 0.0))
                out[row["model"]] = (n + 1, total + usd)
    return out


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
