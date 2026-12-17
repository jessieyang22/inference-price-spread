import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import analyze as a  # noqa: E402


def ep(provider, inp, out, quant="bf16", ctx=128000, tools=True, up=99.9, status=0):
    return {
        "provider_name": provider,
        "pricing": {"prompt": str(inp / 1e6), "completion": str(out / 1e6)},
        "quantization": quant,
        "context_length": ctx,
        "supported_parameters": ["tools", "max_tokens"] if tools else ["max_tokens"],
        "uptime_last_1d": up,
        "status": status,
    }


def test_blend_is_3_to_1():
    assert abs(a.blended(ep("x", 1.0, 5.0)) - 2.0) < 1e-9


def test_free_and_down_endpoints_dropped():
    eps = [ep("free", 0, 0), ep("down", 1, 1, status=-2), ep("ok", 1, 1)]
    assert [e["provider_name"] for e in a.usable(eps)] == ["ok"]


def test_too_few_endpoints_skipped():
    assert a.analyze_model("m", [ep("a", 1, 1), ep("b", 2, 2)]) is None


def test_cheapest_flags_and_spec_pick():
    eps = [
        ep("cheap", 0.5, 0.5, quant="fp4", ctx=32000, tools=False, up=95.0),
        ep("mid", 1.0, 1.0),
        ep("pricey", 3.0, 3.0),
    ]
    r = a.analyze_model("m", eps)
    assert r["cheapest_provider"] == "cheap"
    assert r["cheapest_lower_precision"] == 1
    assert r["cheapest_short_context"] == 1
    assert r["cheapest_no_tools"] == 1
    assert r["cheapest_low_uptime"] == 1
    assert r["cheapest_meets_spec"] == 0
    assert r["spec_price"] == 1.0
    assert r["spec_premium_over_cheapest"] == 1.0
    assert r["max_over_min"] == 6.0
    assert r["spec_saving_vs_median"] == 0.0


def test_cheapest_can_meet_spec():
    r = a.analyze_model("m", [ep("a", 1, 1), ep("b", 2, 2), ep("c", 4, 4)])
    assert r["cheapest_meets_spec"] == 1
    assert r["spec_premium_over_cheapest"] == 0.0


def test_unknown_precision_fails_spec_when_known_exists():
    r = a.analyze_model("m", [ep("a", 1, 1, quant="unknown"), ep("b", 2, 2), ep("c", 4, 4)])
    assert r["cheapest_unknown_precision"] == 1
    assert r["cheapest_meets_spec"] == 0


def test_summary_on_real_results_is_consistent():
    root = Path(__file__).resolve().parent.parent
    s = json.loads((root / "results" / "summary.json").read_text())
    import csv
    rows = list(csv.DictReader(open(root / "results" / "per_model.csv")))
    assert s["n_models"] == len(rows)
    assert s["n_endpoints"] == sum(int(r["n_endpoints"]) for r in rows)
    assert all(float(r["max_over_min"]) >= 1 for r in rows)
    assert 0 <= s["share_cheapest_meets_spec"] <= 1
