# inference-price-spread

How far apart are inference providers on price for the same open-weight model, and how much of the "pick the cheapest host" saving is left once you only compare like with like?

Built with RouterPlus in mind. RouterPlus (YC Fall 2026, San Francisco) is an LLM gateway and inference marketplace. It tests models on a team's own traffic, has providers compete to serve the chosen model, checks that the provider can handle peak load, and keeps a backup provider ready, all behind one API ([routerplus.com](https://www.routerplus.com), [YC page](https://www.ycombinator.com/companies/routerplus)). This repo measures the gap that kind of marketplace lives in, using only public data.

## Data

One snapshot of OpenRouter's public, no-key API, taken 2026-12-17 17:08 UTC:

- `GET https://openrouter.ai/api/v1/models` for the model list (open-weight, text output, base IDs only, so no `:free`, `:batch`, or `:tee` variants)
- `GET https://openrouter.ai/api/v1/models/{id}/endpoints` for every host serving each model, with its price, quantization, context length, supported parameters, status, and last-day uptime

The raw snapshot is not committed (OpenRouter's data, about 1.4 MB). `python3 src/fetch.py` pulls a fresh one into `data/raw/`.

## Method

- Blended price = 0.75 x input price + 0.25 x output price, in USD per 1M tokens. That is a 3:1 input:output token mix, the convention Artificial Analysis uses.
- A model counts if it has at least 3 live, paid hosts (status 0, price above zero).
- The "spec" a buyer can see on every listing: precision at least as high as the best host offers (bf16/fp16 above fp8/int8 above fp4-class, unknown fails when any host discloses), context at least 90% of the longest host, tool calling if any host supports it, and last-day uptime of at least 99%.
- The spec-matched pick is the cheapest host that meets all four.

## Results (snapshot 2026-12-17)

68 open-weight models had 3 or more paid hosts, 775 host listings in all.

| Measure | Value |
|---|---|
| Median priciest-to-cheapest price ratio for the same model | 2.37x |
| Models where the priciest host is at least 2x the cheapest | 64.7% |
| Median saving from the cheapest host vs the median host | 35.3% |
| Cheapest host runs lower precision than the best host | 36.8% |
| Cheapest host does not disclose precision | 17.6% |
| Cheapest host has under 90% of the longest context | 14.7% |
| Cheapest host lacks tool calling when others have it | 13.2% |
| Cheapest host below 99% uptime over the last day | 16.2% |
| Cheapest host meets the full spec | 29.4% |

Of the 62 models where some host meets the full spec, the cheapest spec-matched host costs a median 22.6% more than the cheapest host overall. It still saves a median 20.0% vs the median host, compared with 34.6% for the raw cheapest on those same models.

**Finding.** The price spread is real (a median 2.37x between hosts of the same weights), but the cheapest listing is like-for-like only 29.4% of the time. About two-fifths of the headline saving goes away once precision, context, tools, and uptime are matched, and a real 20.0% saving vs the median host is still left. That leftover is the part a router can bank without changing what the model does.

Per-model detail is in `results/per_model.csv` and the headline numbers in `results/summary.json`.

## Run

```
python3 src/fetch.py        # pulls a fresh snapshot (about 150 API calls, no key)
python3 src/analyze.py      # writes results/
python3 -m pytest -q tests  # unit tests plus the README-numbers check
```

## Limits

- One snapshot. Prices and uptime move daily, so these are a point-in-time read.
- Listed specs only. Two hosts with the same label can still differ in output quality (quantization method, sampling defaults, chat templates). Testing that needs real traffic, which is what RouterPlus does with customer evals.
- Uptime is OpenRouter's last-day number per host, not a load test. Latency and throughput were empty for most hosts in this pull, so they are left out.
- Blended price assumes a 3:1 token mix. Agent traffic with long contexts skews more toward input, which would change the ranking for hosts priced unevenly on input vs output.
- No cache-read discounts or batch tiers are counted.
