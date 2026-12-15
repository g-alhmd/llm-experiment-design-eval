# Evaluating LLM-proposed experimental designs for tabular ML (QC5003 Assessment 2, Theme 2)

Question: how sound are experimental designs that LLMs propose for published tabular-ML problems, and do the
model tier or the prompt format change the score?
Study: 6 papers x 2 models (GPT-6.2 Sol, GPT-6 Luna) x 2 prompts (basic, structured) x 3 repeats = 72 designs,
scored 0-12 on a six-criterion rubric (v1.0).

**Scoring status:** all 72 designs were scored by an LLM judge (Claude Sonnet 5.5, Anthropic; version supplied after scoring, see
`scoring/llm_judge/README.md`) applying rubric v1.0. Two completed evaluator sheets for a 12-design subset are in
`scoring/human_ratings/`. They match the judge on 71/72 criterion scores and each other on 72/72
(`results/human_llm_agreement.*`), but their independence is unverified, so they are a consistency check, not validation.

## Rerun (no model calls, no API key, CPU only)
```bash
pip install -r requirements.txt                  # tested with Python 3.12
python -I src/00_build_score_table.py            # checks the score table against sheet, key and raw outputs
python -I src/01_analyze.py                      # results/*.csv, results/summary.json
python -I src/02_robustness_and_figures.py       # results/robustness.json, figures/
python -I src/03_interrater_agreement.py         # human-human agreement and report/generated_agreement.tex
python -I src/05_human_llm_agreement.py         # human vs LLM agreement via data/human_subset_key.csv, with 95% CIs
python -I src/06_ci_supplement.py               # extra 95% CIs (per-criterion contrasts, per-paper gains, rates)
python -B -m generation.validate_results generation/raw    # should report 72 files, 0 failed
cd report && latexmk -pdf main.tex               # two-column report (also uploadable to Overleaf as a project)
```
`src/04_make_rating_sheets.py` recreates the rating material and never overwrites a sheet.
Bootstrap seeds are fixed in the scripts (20261211, 7, 20261213).

## Contents
| Path | What |
|---|---|
| `generation/raw/` | All 72 raw model responses with exact prompts, tokens, latency, cost and retry history |
| `generation/manifest.csv` | One row per run |
| `configs/experiment_config.yaml` | Model IDs, reasoning effort, max output tokens, repeats (runs 30 Nov - 1 Dec 2026) |
| `data/paper_inputs.json` | The masked problems the models saw |
| `data/reference_designs_EVALUATOR_ONLY.json` | Published designs, never shown to a model |
| `data/scores_all_72.csv` | Score table used by the analysis |
| `data/blind_key_recovered.json` | Blind ID to experiment ID |
| `data/human_subset_key.csv` | The 12 designs for human rating (raters should not open `data/`) |
| `scoring/llm_judge/` | LLM-judge scores and reasons for all 72 (10 worked examples + 62) |
| `scoring/human_ratings/` | Instructions, the 12 designs and blank sheets for human raters |
| `docs/` | Rubric v1.0 and scoring guide (the guide describes the original plan; this README describes what was done) |
| `src/`, `results/`, `figures/` | Scripts and their outputs |
| `report/`, `slides/` | Paper (LaTeX and PDF) and talk slides |

Running the generation again would need an OpenAI key and the original runner, which is not included.
No API keys or passwords are stored.
