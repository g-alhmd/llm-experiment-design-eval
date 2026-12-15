# LLM-judge scores (not human ratings)

`llm_judge_scores_all_72.csv` holds all 72 designs with a score and a one-sentence reason per criterion.
It merges the two sheets used in the study: 10 worked examples (`source = worked_example`) and the other
62 designs (`source = llm_judge`). Both were scored by a large language model applying rubric v1.0.
No independent human verification of these scores is recorded. Human ratings live in `../human_ratings/`.

Judge model: the 62 `llm_judge` rows were scored by Claude Sonnet 5.5 (Anthropic) through the Claude chat interface on
12 December 2026. The version was supplied by the team after scoring (it was not logged at the time); settings were not
recorded. The model used for the 10 `worked_example` rows was not recorded.
