"""Price spread across inference providers for the same open-weight model,
and how much of the "cheapest provider" saving survives a like-for-like spec check.

Input: the newest data/raw/openrouter_endpoints_*.json written by fetch.py.
Output: results/summary.json and results/per_model.csv.

Blended price = 0.75 * input price + 0.25 * output price, in USD per 1M tokens
(a 3:1 input:output token mix, the convention Artificial Analysis uses).
"""
import csv
import glob
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIN_ENDPOINTS = 3           # a model needs at least this many priced, live hosts to count
UPTIME_FLOOR = 99.0         # percent, last 1 day, for the spec-matched pick
CONTEXT_SHARE = 0.9         # spec-matched pick must offer >= 90% of the model's longest context

PRECISION_RANK = {
    "fp32": 3, "fp16": 3, "bf16": 3,
    "fp8": 2, "int8": 2,
    "fp6": 1, "fp4": 1, "mxfp4": 1, "nvfp4": 1, "int4": 1,
}


def blended(ep):
    p = ep.get("pricing") or {}
    try:
        inp = float(p.get("prompt", "nan")) * 1e6
        out = float(p.get("completion", "nan")) * 1e6
    except (TypeError, ValueError):
        return None
    if inp != inp or out != out or inp < 0 or out < 0:
        return None
    return 0.75 * inp + 0.25 * out


def precision(ep):
    return PRECISION_RANK.get((ep.get("quantization") or "unknown").lower())


def has_tools(ep):
    return "tools" in (ep.get("supported_parameters") or [])


def usable(eps):
    """Live endpoints with a positive price (free tiers are rate-limited promos, not a host choice)."""
    out = []
    for e in eps:
        b = blended(e)
        if b is None or b <= 0:
            continue
        if e.get("status", 0) != 0:
            continue
        out.append(dict(e, _blend=b))
    return out


def meets_spec(e, max_ctx, best_prec, any_tools):
    """Like-for-like with the model's best available offering, on what a buyer can see."""
    if best_prec is not None and (precision(e) is None or precision(e) < best_prec):
        return False
    if (e.get("context_length") or 0) < CONTEXT_SHARE * max_ctx:
        return False
    if any_tools and not has_tools(e):
        return False
    up = e.get("uptime_last_1d")
    if up is None or up < UPTIME_FLOOR:
        return False
    return True


def analyze_model(model_id, eps):
    eps = usable(eps)
    if len(eps) < MIN_ENDPOINTS:
        return None
    prices = [e["_blend"] for e in eps]
    cheapest = min(eps, key=lambda e: e["_blend"])
    max_ctx = max(e.get("context_length") or 0 for e in eps)
    precs = [precision(e) for e in eps if precision(e) is not None]
    best_prec = max(precs) if precs else None
    any_tools = any(has_tools(e) for e in eps)
    ups = [e["uptime_last_1d"] for e in eps if e.get("uptime_last_1d") is not None]
    med_up = statistics.median(ups) if ups else None

    spec = [e for e in eps if meets_spec(e, max_ctx, best_prec, any_tools)]
    spec_cheapest = min(spec, key=lambda e: e["_blend"]) if spec else None
    median_price = statistics.median(prices)

    cp = precision(cheapest)
    cu = cheapest.get("uptime_last_1d")
    return {
        "model": model_id,
        "n_endpoints": len(eps),
        "min_price": round(min(prices), 6),
        "median_price": round(median_price, 6),
        "max_price": round(max(prices), 6),
        "max_over_min": round(max(prices) / min(prices), 4),
        "cheapest_provider": cheapest.get("provider_name"),
        "cheapest_quant": cheapest.get("quantization"),
        "cheapest_lower_precision": int(cp is not None and best_prec is not None and cp < best_prec),
        "cheapest_unknown_precision": int(cp is None),
        "cheapest_short_context": int((cheapest.get("context_length") or 0) < CONTEXT_SHARE * max_ctx),
        "cheapest_no_tools": int(any_tools and not has_tools(cheapest)),
        "cheapest_low_uptime": int(cu is None or cu < UPTIME_FLOOR),
        "cheapest_below_median_uptime": int(cu is not None and med_up is not None and cu < med_up),
        "cheapest_meets_spec": int(spec_cheapest is not None and spec_cheapest is cheapest),
        "has_spec_endpoint": int(spec_cheapest is not None),
        "spec_price": round(spec_cheapest["_blend"], 6) if spec_cheapest else "",
        "spec_premium_over_cheapest": round(spec_cheapest["_blend"] / min(prices) - 1, 4) if spec_cheapest else "",
        "cheapest_saving_vs_median": round(1 - min(prices) / median_price, 4),
        "spec_saving_vs_median": round(1 - spec_cheapest["_blend"] / median_price, 4) if spec_cheapest else "",
    }


def summarize(rows, snapshot):
    n = len(rows)
    spec_rows = [r for r in rows if r["has_spec_endpoint"]]

    def share(key, base=rows):
        return round(sum(r[key] for r in base) / len(base), 4) if base else None

    def med(key, base=rows):
        return round(statistics.median(r[key] for r in base), 4) if base else None

    return {
        "snapshot": snapshot,
        "blend": "0.75*input + 0.25*output, USD per 1M tokens",
        "min_endpoints": MIN_ENDPOINTS,
        "uptime_floor_pct": UPTIME_FLOOR,
        "context_share": CONTEXT_SHARE,
        "n_models": n,
        "n_endpoints": sum(r["n_endpoints"] for r in rows),
        "median_max_over_min": med("max_over_min"),
        "share_spread_ge_2x": round(sum(r["max_over_min"] >= 2 for r in rows) / n, 4),
        "median_cheapest_saving_vs_median": med("cheapest_saving_vs_median"),
        "share_cheapest_lower_precision": share("cheapest_lower_precision"),
        "share_cheapest_unknown_precision": share("cheapest_unknown_precision"),
        "share_cheapest_short_context": share("cheapest_short_context"),
        "share_cheapest_no_tools": share("cheapest_no_tools"),
        "share_cheapest_low_uptime": share("cheapest_low_uptime"),
        "share_cheapest_meets_spec": share("cheapest_meets_spec"),
        "n_models_with_spec_endpoint": len(spec_rows),
        "median_spec_premium_over_cheapest": med("spec_premium_over_cheapest", spec_rows),
        "median_spec_saving_vs_median": med("spec_saving_vs_median", spec_rows),
        "median_cheapest_saving_vs_median_spec_models": med("cheapest_saving_vs_median", spec_rows),
    }


def main(path=None):
    path = path or sorted(glob.glob(str(ROOT / "data" / "raw" / "openrouter_endpoints_*.json")))[-1]
    raw = json.loads(Path(path).read_text())
    rows = []
    for mid, v in sorted(raw["models"].items()):
        if not isinstance(v, dict) or "endpoints" not in v:
            continue
        r = analyze_model(mid, v["endpoints"])
        if r:
            rows.append(r)
    summary = summarize(rows, raw["fetched_at"])
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with open(out / "per_model.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
