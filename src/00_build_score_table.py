"""Rebuild data/scores_all_72.csv from the LLM-judge score sheet, the blind key and the run manifest.

Run: python -I src/00_build_score_table.py
Exits with an error if the score columns differ from the committed table.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CRIT = ['datasets', 'baselines', 'metrics', 'data_split', 'statistics', 'reproducibility']

sheet = pd.read_csv(ROOT / 'scoring/llm_judge/llm_judge_scores_all_72.csv')
key = json.loads((ROOT / 'data/blind_key_recovered.json').read_text())
committed = pd.read_csv(ROOT / 'data/scores_all_72.csv')

rows = []
for _, r in sheet.iterrows():
    k = key[r.blind_id]
    exp_id = k if isinstance(k, str) else k['experiment_id']
    record = json.loads(next((ROOT / 'generation/raw').glob(
        '{}/{}/{}/run_{:02d}.json'.format(exp_id.split('__')[0], exp_id.split('__')[1],
                                          exp_id.split('__')[2], int(exp_id.split('__r')[1])))).read_text())
    assert record['experiment_id'] == exp_id and record['paper_id'] == r.paper_id, r.blind_id
    rows.append(dict(blind_id=r.blind_id, experiment_id=exp_id, **{c: int(r[c]) for c in CRIT},
                     total=int(sum(r[c] for c in CRIT)),
                     contamination=int(r.contamination_flag), hallucination=int(r.hallucination_flag)))

built = pd.DataFrame(rows).set_index('blind_id').sort_index()
old = committed.set_index('blind_id').sort_index()
cols = ['experiment_id', *CRIT, 'total', 'contamination', 'hallucination']
if len(built) != 72 or not (built[cols] == old[cols]).all().all():
    sys.exit('MISMATCH between the score sheet and data/scores_all_72.csv')
print('OK: 72 designs; score table matches the LLM-judge sheet, blind key and raw outputs.')
