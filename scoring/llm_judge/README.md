# LLM-judge scores (not human ratings)

`llm_judge_scores_all_72.csv` holds all 72 designs with a score and a one-sentence reason per criterion.
It merges the two sheets used in the study: 10 worked examples (`source = worked_example`) and the other
62 designs (`source = llm_judge`). Both were scored by a large language model applying rubric v1.0.
No independent human verification of these scores is recorded. Human ratings live in `../human_ratings/`.

Judge model: the 62 `llm_judge` rows were scored by Claude (Anthropic) on 12 December 2026; the exact version
was not recorded. The model used for the 10 `worked_example` rows was not recorded.
