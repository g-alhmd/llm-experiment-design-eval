"""Create the blank sheets for independent HUMAN rating (12 designs = 6 basic/structured pairs).

Run: python -I src/04_make_rating_sheets.py
Never overwrites an existing rating sheet, so filled-in ratings are safe.
"""
import json
import random
from pathlib import Path

import docx
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'scoring/human_ratings'
SEED = 20261213
CRIT = ['datasets', 'baselines', 'metrics', 'data_split', 'statistics', 'reproducibility']
FLAGS = ['contamination_flag', 'hallucination_flag']


def choose_subset():
    """One matched basic/structured pair per paper (3 per model), excluding the worked examples."""
    df = pd.read_csv(ROOT / 'data/scores_all_72.csv')
    sheet = pd.read_csv(ROOT / 'scoring/llm_draft/llm_drafted_scores_all_72.csv')
    worked = set(sheet.loc[sheet.source == 'worked_example', 'blind_id'])
    df[['paper', 'model', 'prompt', 'run']] = df.experiment_id.str.split('__', expand=True)
    rng = random.Random(SEED)
    models = sorted(df.model.unique()) * 3
    rng.shuffle(models)
    picked = []
    for paper, model in zip(sorted(df.paper.unique()), models):
        cell = df[(df.paper == paper) & (df.model == model) & ~df.blind_id.isin(worked)]
        runs = sorted(set(cell[cell['prompt'] == 'basic'].run) & set(cell[cell['prompt'] == 'structured'].run))
        run = rng.choice(runs)
        picked += cell[cell.run == run].to_dict('records')
    rng.shuffle(picked)
    for i, row in enumerate(picked, 1):
        row['rating_id'] = f'H{i:02d}'
    return picked


def designs_document(picked):
    inputs = {}
    doc = docx.Document()
    doc.add_heading('12 designs to rate (read with the rubric)', 0)
    doc.add_paragraph('Score only what is written. Assumptions and risks are context and earn no credit. '
                      'Do not open any other score file, and do not use an AI tool.')
    for row in picked:
        paper, model, prompt, run = row['experiment_id'].split('__')
        rec = json.loads((ROOT / f'generation/raw/{paper}/{model}/{prompt}/run_{int(run[1:]):02d}.json').read_text())
        doc.add_heading(f"{row['rating_id']}: paper {paper}", 1)
        problem = [l for l in rec['user_prompt'].splitlines() if l.startswith(('research_problem', 'method_context'))]
        for line in problem:
            doc.add_paragraph(line)
        for key, value in rec['parsed_response'].items():
            if key == 'paper_id':
                continue
            doc.add_heading(key.replace('_', ' ').title(), 2)
            if isinstance(value, dict):
                for item in value['recommendations']:
                    doc.add_paragraph(item, style='List Bullet')
                doc.add_paragraph('Justification: ' + value['justification'])
            else:
                for item in value if isinstance(value, list) else [value]:
                    doc.add_paragraph(str(item), style='List Bullet')
    doc.save(OUT / 'designs_to_rate.docx')


def rating_sheet(picked, path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = 'ratings'
    head = ['rating_id', 'paper_id', *CRIT, *FLAGS, 'notes']
    ws.append(head)
    for row in sorted(picked, key=lambda r: r['rating_id']):
        ws.append([row['rating_id'], row['experiment_id'].split('__')[0]])
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill('solid', fgColor='D9E2F3')
    for i, name in enumerate(head, 1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = 60 if name == 'notes' else max(12, len(name) + 3)
    scores = DataValidation(type='list', formula1='"0,1,2"', allow_blank=True)
    flags = DataValidation(type='list', formula1='"0,1"', allow_blank=True)
    ws.add_data_validation(scores)
    ws.add_data_validation(flags)
    scores.add('C2:H13')
    flags.add('I2:J13')
    ws.freeze_panes = 'C2'
    about = wb.create_sheet('rater')
    about.append(['Your full name', None])
    about.append(['Date you rated', None])
    about.append(['I scored these myself, without AI tools and without seeing other scores (yes/no)', None])
    about.column_dimensions['A'].width = 85
    about.column_dimensions['B'].width = 30
    for row in about.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical='top')
    wb.save(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    picked = choose_subset()
    pd.DataFrame(picked)[['rating_id', 'blind_id', 'experiment_id']].sort_values('rating_id').to_csv(
        ROOT / 'data/human_subset_key.csv', index=False)
    designs_document(picked)
    for letter in 'AB':
        path = OUT / f'rating_sheet_rater_{letter}.xlsx'
        if path.exists():
            print('kept existing', path.name)
        else:
            rating_sheet(picked, path)
            print('wrote', path.name)


if __name__ == '__main__':
    main()
