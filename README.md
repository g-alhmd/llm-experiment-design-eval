# Evaluating LLM-proposed experimental designs for tabular ML (QC5003 Assessment 2, Theme 2)

Question: how sound are experimental designs that LLMs propose for published tabular-ML problems, and do the model tier or the prompt format change the score?
Design: 6 papers x 2 models (GPT-6.2 Sol, GPT-6 Luna) x 2 prompts (basic, structured) x 3 repeats = 72 designs, scored 0-12 on a frozen six-criterion rubric (v1.0).

## Rerun the analysis (no model calls, no API key)
```bash
pip install -r requirements.txt          # Python 3.10+; tested with 3.12, CPU only
python -I src/01_analyze.py              # tables -> results/*.csv, results/summary.json
python -I src/02_robustness_and_figures.py   # results/robustness.json, figures/*.png|pdf
cd report && latexmk -pdf main.tex       # rebuilds the paper (needs a LaTeX install)
```
Random seeds: bootstrap seeds are fixed in the scripts (20261211 and 7), so numbers are reproducible.
Optionally validate the raw generation records: `python -B -m generation.validate_results generation/raw`

## Contents
| Path | What |
|---|---|
| `generation/raw/` | All 72 immutable raw model responses (exact prompts, raw text, parsed JSON, tokens, latency, cost, retry history) |
| `generation/manifest.csv` | One row per run (model, prompt, run, timestamps, cost) |
| `configs/experiment_config.yaml` | Frozen settings: model IDs `gpt-6.2-sol`, `gpt-6-luna`, low reasoning effort, max 1800 output tokens, provider-default sampling, 3 repeats. Runs 30 Nov-1 Dec 2026 |
| `data/paper_inputs.json` | The masked 2-line problems that models saw |
| `data/reference_designs_EVALUATOR_ONLY.json` | Published designs; never shown to a model |
| `data/scores_all_72.csv` | Final score table (6 criteria, flags, model, prompt, run, word count, cost) |
| `data/blind_key_recovered.json` | Blind ID -> experiment ID (recovered by text matching; checked against paper IDs) |
| `scoring/` | Score sheet with a one-sentence reason for each of the 62 scored designs |
| `docs/` | Rubric v1.0, scoring review notes (borderline decisions) |
| `src/` | Analysis scripts |
| `results/`, `figures/` | Generated tables and figures |
| `report/` | LaTeX source and PDF of the paper |
| `slides/` | Talk slides (.pptx) and build script |

## Important notes
- To regenerate model outputs you need an OpenAI key in `OPENAI_API_KEY` and the original runner (not included); the raw outputs are saved, so scoring and statistics can be checked without it.
- Scores for the 62 designs were drafted with LLM assistance following the written rubric and are provisional until verified by human raters. Second-rater agreement (Cohen's kappa) has not been computed.
- No API keys, passwords or personal data are stored in any file.
- Tested: re-running the two scripts from a clean checkout reproduces every number in the paper.
