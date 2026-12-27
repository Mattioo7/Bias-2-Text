"""Token usage and cost of the OpenAI calls made during one b2t.py run.

b2t.py calls start_step() before each step. Every API call then goes through record(), which
adds the call to the step's totals and, if the step has a log file, appends one JSON line per
call to it. The log files sit next to the cached results (caption pool, keywords, run directory),
so the cost of a cached result can still be read later, after the run that paid for it.
"""

import json
import os
import threading
import time

# USD per 1M tokens, standard tier, short context.
# Source: developers.openai.com/api/docs/pricing, read on 2026-12-06. Update when prices change.
PRICES = {
    "gpt-6-luna": dict(input=0.10, cached_input=0.01, output=0.50),
    "gpt-5.6-luna": dict(input=0.20, cached_input=0.02, output=1.20),
    "gpt-4o": dict(input=2.50, cached_input=1.25, output=10.00),
    "gpt-4o-mini": dict(input=0.15, cached_input=0.075, output=0.60),
}

_TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")

_RUN_ID = time.strftime("%Y-%m-%d %H:%M:%S")  # start of this process, stored in every log line

_step = None       # name of the current step, e.g. "captioning"
_log_path = None   # JSON lines file of the current step, or None
_totals = {}       # step -> {"model", "requests", token fields..., "cost_usd"}
_lock = threading.Lock()  # record() is called from several threads at once (parallel API calls)


def start_step(step, log_path=None):
    global _step, _log_path
    _step, _log_path = step, log_path


def cost_usd(model, input_tokens, cached_input_tokens, output_tokens):
    """None for a model without a price in PRICES. Reasoning tokens are part of output_tokens."""
    price = PRICES.get(model)
    if price is None:
        return None
    return ((input_tokens - cached_input_tokens) * price["input"]
            + cached_input_tokens * price["cached_input"]
            + output_tokens * price["output"]) / 1e6


def record(model, response, **extra):
    """Adds one chat.completions response to the current step. extra (e.g. image=...) goes to the log only."""
    usage = response.usage
    if usage is None:
        return
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    completion_details = getattr(usage, "completion_tokens_details", None)
    entry = {
        "model": model,
        "input_tokens": usage.prompt_tokens,
        "cached_input_tokens": getattr(prompt_details, "cached_tokens", 0) or 0,
        "output_tokens": usage.completion_tokens,
        "reasoning_tokens": getattr(completion_details, "reasoning_tokens", 0) or 0,
    }
    entry["cost_usd"] = cost_usd(model, entry["input_tokens"], entry["cached_input_tokens"], entry["output_tokens"])

    with _lock:
        _add(entry, extra)


def _add(entry, extra):
    step = _step or "other"
    model = entry["model"]
    totals = _totals.setdefault(step, {"model": model, "requests": 0, **{f: 0 for f in _TOKEN_FIELDS},
                                       "cost_usd": 0.0})
    totals["requests"] += 1
    for field in _TOKEN_FIELDS:
        totals[field] += entry[field]
    totals["cost_usd"] = None if entry["cost_usd"] is None or totals["cost_usd"] is None \
        else totals["cost_usd"] + entry["cost_usd"]

    if _log_path:
        os.makedirs(os.path.dirname(_log_path) or ".", exist_ok=True)
        with open(_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, "run": _RUN_ID, **extra, **entry}) + "\n")


def read_log(path):
    """The lines of a usage.jsonl, or [] if there is none."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def logged_cost(entries):
    """(USD, requests) of a cached result from its log lines. Only the latest run counts: --force makes the
    result again and appends to the same log. Retries within that run stay, they are part of the cost.
    USD is None without lines or without a price."""
    latest = [e for e in entries if e.get("run") == entries[-1].get("run")]
    costs = [e["cost_usd"] for e in latest]
    return (None if not costs or None in costs else sum(costs)), len(latest)


def logged_cost_images(entries, images):
    """(USD, images with a cost) of the given images, each one from the latest run that captioned it."""
    by_image = {}
    for e in entries:
        by_image.setdefault(e.get("image"), []).append(e)
    costs = [logged_cost(by_image[image])[0] for image in images if image in by_image]
    costs = [c for c in costs if c is not None]
    return sum(costs), len(costs)


def summary():
    """Totals of this run per step, plus the cost per 1000 requests (= per 1000 images for captioning and VQA)."""
    steps = {}
    for step, totals in _totals.items():
        per_1000 = None if totals["cost_usd"] is None else totals["cost_usd"] / totals["requests"] * 1000
        steps[step] = {**totals, "cost_usd_per_1000_requests": per_1000}
    costs = [s["cost_usd"] for s in steps.values()]
    total = None if None in costs else sum(costs)
    return {"steps": steps, "total_cost_usd": total, "prices_usd_per_1m_tokens": PRICES}


def print_summary():
    if not _totals:
        return
    print("\nOpenAI API usage in this run (new calls only, cached steps cost nothing):")
    for step, s in summary()["steps"].items():
        cost = "n/a (no price)" if s["cost_usd"] is None else \
            f"${s['cost_usd']:.4f} (${s['cost_usd_per_1000_requests']:.4f} / 1000 requests)"
        print(f"  {step:<11} {s['model']:<13} {s['requests']:>6} requests, "
              f"input {s['input_tokens']:,} (cached {s['cached_input_tokens']:,}), "
              f"output {s['output_tokens']:,} (reasoning {s['reasoning_tokens']:,}), {cost}")
        print(f"  {'':<11} per request: input {s['input_tokens'] / s['requests']:.0f}, "
              f"output {s['output_tokens'] / s['requests']:.0f} tokens")
    total = summary()["total_cost_usd"]
    if total is not None:
        print(f"  total: ${total:.4f}")


def save_summary(path):
    if not _totals:
        return
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary(), f, indent=2)
    print(f"API usage stored in \"{path}\"")
