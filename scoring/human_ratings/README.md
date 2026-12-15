# Human ratings

**Status (December 2026):** both sheets are filled in (dated 2026-12-13) with scores identical to each other, and
71/72 identical to the LLM judge. The rater names stored inside the workbooks have NOT been confirmed to be the actual
evaluators, and have not been changed. Rename only after the team confirms who scored each sheet and when.

*Original instruction:* the sheets were meant to be blank until a team member filled one in. Do not copy scores from any other file
into them: the ratings are only meaningful if they are your own.

## How to rate (about 1 hour; two different people)
1. Read `docs/evaluation_rubric.docx` (Sections 2-5).
2. Take one sheet: `rating_sheet_rater_A.xlsx` or `rating_sheet_rater_B.xlsx`.
3. Read `designs_to_rate.docx` and score H01-H12 in the `ratings` tab (0/1/2; flags 0/1).
4. In the `rater` tab, enter your name, the date and `yes` if you scored alone, without AI tools and
   without seeing any other scores. If you have already seen the LLM-judge scores, ask someone who has not.
5. Do not discuss the designs until both sheets are saved. Do not open `data/` or `scoring/llm_judge/`.

## Then
```bash
python -I src/03_interrater_agreement.py
cd report && latexmk -pdf main.tex
```
The report fills in the agreement table and the wording about human checking by itself.
Keep the sheets exactly as each person saved them; record any agreed adjudication in a separate file.
