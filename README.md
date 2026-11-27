# Football xG + Expected Threat → automatic Bangla match report

![repo health](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TasnimPuc/bd-rooftop-solar-calculator/main/.github/health/badge.json)

Turns StatsBomb event data into **football analytics plus Bangla content** that can be posted as is:
an own **xG model**, an **Expected Threat (xT)** grid, match visuals, and a **Bangla match report + Facebook post** that an
LLM writes **only from computed facts**. Every number in the text is checked against those facts.

```
StatsBomb events ─► shots ─► xG (LightGBM, freeze-frame features) ─┐
                 └► passes + carries ─► xT grid (16×12) ─────────────┼─► match facts (JSON) ─► LLM ─► number check ─► Bangla report
                                                    match: shot map · xG race · pass networks · xT leaders ─┘
```

## What's inside
- **Data:** StatsBomb Open Data, all men's competitions (~3,000 matches). Each competition-season is downloaded once and
  cached in your GCS bucket.
- **xG:** three models scored on **held-out matches**: a distance + angle baseline, **LightGBM** with freeze-frame features
  (defenders in the shot cone, keeper position, assist type, pressure), and StatsBomb's own xG as the benchmark. Metrics:
  log-loss, Brier, AUROC and a calibration plot. Penalties get a fixed xG equal to their training conversion rate.
- **xT:** Karun Singh's Expected Threat, solved on a 16×12 grid from open-play passes, carries and shots.
- **Match analysis:** score and shoot-out, goals with assists, shot map (size = xG), xG race, starting-XI pass networks, and the
  players whose successful passes and carries added the most xT.
- **Bangla report:**
  - The LLM gets only `facts.json` and writes the match report plus a Facebook post.
  - The check converts Bangla digits and flags any number that is not in the facts. Flagged text gets one repair round.
  - Backends: Claude (`ANTHROPIC_API_KEY`), any OpenAI-compatible API, local Qwen3-4B on a T4, or a fixed Bangla template
    when no LLM is available.
- **Resumable:** shards, the xG model (with its per-round validation history), the xT grid and reports are saved in the
  bucket. A rerun loads them and shows the saved values.

## Results
After a run, see `results/RESULTS.md`, `results/figures/`, and `report/match_report_bn.md`.
Example match: 2022 World Cup final, Argentina 3-3 France (4-2 on penalties).

## Run (Kaggle)
1. Import `notebooks/football_xt_bangla_report.ipynb` → Internet **On** → GPU T4 (only for the local LLM).
2. Optional: Add-ons → Google Cloud Services → Cloud Storage (checkpoints), and secret `ANTHROPIC_API_KEY` for the best Bangla.
3. Choose the match in the Config cell (`competition`, `season`, `home`, `away`) → *Run All*.
4. Download `results_for_github.zip` from the Output tab and unzip it into this folder.

## Repository
```
notebooks/football_xt_bangla_report.ipynb   full pipeline (sectioned)
models/      xg_lgbm.txt (+ training history), xt_grid.npy   ← from the run
results/     RESULTS.md, results.json, xT players, figures    ← from the run
report/      facts.json, match_report_bn.md, facebook_post_bn.txt ← from the run
tools/build_notebook.py                     regenerates the notebook
tests/test_notebook.py                      offline tests (cells compile, shot geometry, xT zones, number check)
```

## Data and credit
Data: **StatsBomb Open Data** (https://github.com/statsbomb/open-data). Use is governed by StatsBomb's Public Data User
Agreement (`LICENSE.pdf` in their repo); credit StatsBomb in anything you publish. xT method: Karun Singh, *Introducing Expected Threat* (2018).

Code: MIT.
