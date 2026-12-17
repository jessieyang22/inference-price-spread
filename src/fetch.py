"""Pull a snapshot of OpenRouter's public model and per-provider endpoint data.

No API key is needed. Endpoints used:
  GET https://openrouter.ai/api/v1/models
  GET https://openrouter.ai/api/v1/models/{id}/endpoints
"""
import json
import sys
import time
import subprocess
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://openrouter.ai/api/v1"
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"


def get(url):
    # curl uses the system trust store, which avoids certifi issues on some Python installs
    out = subprocess.run(["curl", "-sS", "--fail", "-A", "inference-price-spread/0.1", url],
                         capture_output=True, text=True, timeout=60, check=True).stdout
    return json.loads(out)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%MZ")
    models = get(f"{BASE}/models")["data"]
    # open-weight, text-out models only: the ones several hosts can serve
    targets = [m for m in models
               if m.get("is_open_weight")
               and "text" in (m.get("architecture", {}).get("output_modalities") or [])
               and ":" not in m["id"]]  # skip :free, :batch, :tee variants
    out = {"fetched_at": stamp, "n_models_listed": len(models), "models": {}}
    for i, m in enumerate(targets):
        try:
            ep = get(f"{BASE}/models/{m['id']}/endpoints")["data"]
            out["models"][m["id"]] = ep
        except Exception as e:  # keep going, record the miss
            out["models"][m["id"]] = {"error": str(e)}
        time.sleep(0.25)
        if i % 25 == 0:
            print(f"{i}/{len(targets)}", file=sys.stderr)
    path = RAW / f"openrouter_endpoints_{stamp}.json"
    path.write_text(json.dumps(out, indent=1))
    print(path)


if __name__ == "__main__":
    main()
