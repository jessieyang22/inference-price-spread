"""Fails if any headline number in README.md does not match results/summary.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pct(x):
    return f"{x * 100:.1f}%"


def expected():
    s = json.loads((ROOT / "results" / "summary.json").read_text())
    return {
        "n_models": f"{s['n_models']} open-weight models",
        "n_endpoints": f"{s['n_endpoints']} host listings",
        "median_max_over_min": f"{s['median_max_over_min']:.2f}x",
        "share_spread_ge_2x": pct(s["share_spread_ge_2x"]),
        "median_cheapest_saving_vs_median": pct(s["median_cheapest_saving_vs_median"]),
        "share_cheapest_lower_precision": pct(s["share_cheapest_lower_precision"]),
        "share_cheapest_unknown_precision": pct(s["share_cheapest_unknown_precision"]),
        "share_cheapest_short_context": pct(s["share_cheapest_short_context"]),
        "share_cheapest_no_tools": pct(s["share_cheapest_no_tools"]),
        "share_cheapest_low_uptime": pct(s["share_cheapest_low_uptime"]),
        "share_cheapest_meets_spec": pct(s["share_cheapest_meets_spec"]),
        "n_models_with_spec_endpoint": f"Of the {s['n_models_with_spec_endpoint']} models",
        "median_spec_premium_over_cheapest": pct(s["median_spec_premium_over_cheapest"]),
        "median_spec_saving_vs_median": pct(s["median_spec_saving_vs_median"]),
        "median_cheapest_saving_vs_median_spec_models": pct(s["median_cheapest_saving_vs_median_spec_models"]),
        "snapshot_date": s["snapshot"][:10],
    }


def test_readme_numbers_match_results():
    readme = (ROOT / "README.md").read_text()
    missing = {k: v for k, v in expected().items() if v not in readme}
    assert not missing, f"README out of date: {missing}"
    print(f"{len(expected())} README numbers match results/summary.json")
