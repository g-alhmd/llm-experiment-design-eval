"""Agreement between independent human raters, and between each human and the LLM-judge scores.

Run: python -I src/03_interrater_agreement.py
Reads every scoring/human_ratings/rating_sheet_*.xlsx. A sheet is used only if it is completely
filled in, names the rater and carries the rater's "yes" declaration. Writes results/agreement.json,
results/agreement.csv (when there is something to report) and report/generated_agreement.tex.
"""
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
RATINGS = ROOT / 'scoring/human_ratings'
CRIT = ['datasets', 'baselines', 'metrics', 'data_split', 'statistics', 'reproducibility']
FLAGS = ['contamination_flag', 'hallucination_flag']
LABEL = {'datasets': 'Datasets', 'baselines': 'Baselines', 'metrics': 'Metrics', 'data_split': 'Data split',
         'statistics': 'Statistics', 'reproducibility': 'Reproducibility'}
NOT_HUMAN = re.compile(r'\b(ai|llm|gpt|claude|demonstration|synthetic)\b', re.I)


def tex_escape(text):
    return re.sub(r'([&%$#_{}])', r'\\\1', re.sub(r'[\\^~]', ' ', text))


def load_sheet(path, ids):
    """Return (rater name, scores) or raise ValueError saying why the sheet cannot be used."""
    wb = openpyxl.load_workbook(path, data_only=True)
    name, _, declared = [wb['rater'].cell(i, 2).value for i in (1, 2, 3)]
    rows = list(wb['ratings'].iter_rows(values_only=True))
    df = pd.DataFrame(rows[1:], columns=rows[0]).dropna(subset=['rating_id'])
    if df[CRIT + FLAGS].isna().all().all():
        raise ValueError('not filled in yet')
    if df[CRIT + FLAGS].isna().any().any():
        raise ValueError(f"{int(df[CRIT + FLAGS].isna().sum().sum())} cells are still blank")
    if not name or str(declared).strip().lower() != 'yes':
        raise ValueError('rater name or "yes" declaration is missing')
    if NOT_HUMAN.search(str(name)) or NOT_HUMAN.search(' '.join(str(v) for v in df.get('notes', []) if v)):
        raise ValueError('the sheet says it is AI-generated or demonstration data')
    df = df.set_index('rating_id').sort_index()
    if list(df.index) != ids:
        raise ValueError('rating IDs do not match data/human_subset_key.csv')
    values = df[CRIT + FLAGS].astype(int)
    if not values[CRIT].isin([0, 1, 2]).all().all() or not values[FLAGS].isin([0, 1]).all().all():
        raise ValueError('a value is outside the allowed range')
    return str(name).strip(), values


def kappa(a, b):
    """Linear-weighted Cohen's kappa; None when both raters gave one and the same value throughout."""
    if len(set(a) | set(b)) < 2:
        return None
    return float(cohen_kappa_score(a, b, labels=[0, 1, 2], weights='linear'))


def compare(a, b):
    rows = []
    for c in CRIT:
        rows.append(dict(criterion=c, n=len(a), exact=float((a[c] == b[c]).mean()), kappa=kappa(a[c], b[c])))
    pooled_a, pooled_b = a[CRIT].values.ravel(), b[CRIT].values.ravel()
    rows.append(dict(criterion='all six pooled', n=len(pooled_a), exact=float((pooled_a == pooled_b).mean()),
                     kappa=kappa(pooled_a, pooled_b)))
    total_mad = float((a[CRIT].sum(axis=1) - b[CRIT].sum(axis=1)).abs().mean())
    return rows, total_mad


def prompt_effect(scores, key):
    """Structured minus basic total on the matched pairs, from the mean of the human raters."""
    total = sum(s[CRIT].sum(axis=1) for s in scores) / len(scores)
    meta = key.set_index('rating_id').experiment_id.str.split('__', expand=True)
    meta.columns = ['paper', 'model', 'prompt', 'run']
    wide = meta.assign(total=total).pivot_table(index=['paper', 'model', 'run'], columns='prompt', values='total')
    d = (wide.structured - wide.basic).values
    rng = np.random.default_rng(20261213)
    boot = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    return dict(n_pairs=len(d), mean=float(d.mean()), lo=float(np.percentile(boot, 2.5)),
                hi=float(np.percentile(boot, 97.5)), wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                losses=int((d < 0).sum()))


def fmt(x):
    return '--' if x is None else f'{x:.2f}'


def write_tex(macros):
    (ROOT / 'report').mkdir(exist_ok=True)
    text = '% Written by src/03_interrater_agreement.py. Do not edit by hand.\n'
    text += ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in macros.items())
    (ROOT / 'report/generated_agreement.tex').write_text(text)


def main():
    key = pd.read_csv(ROOT / 'data/human_subset_key.csv')
    ids = sorted(key.rating_id)
    humans = {}
    for path in sorted(RATINGS.glob('rating_sheet_*.xlsx')):
        try:
            name, values = load_sheet(path, ids)
        except (ValueError, KeyError) as exc:
            print(f'skipped {path.name}: {exc}')
            continue
        if name.lower() in (h.lower() for h in humans):
            print(f'skipped {path.name}: a sheet from {name} is already loaded')
            continue
        humans[name] = values
        print(f'loaded {path.name}: {name}')

    for old in ('agreement.json', 'agreement.csv'):
        (ROOT / 'results' / old).unlink(missing_ok=True)

    if not humans:
        write_tex(dict(
            HumanAbstract='Because our scores are based on one scoring pass by a large language model (LLM) judge, we report '
                          'them as provisional and discuss this limitation.',
            HumanResults='No second-rater data were available when this paper was written, so inter-rater '
                         'agreement is not reported (see Limitations).',
            HumanLimitation=r'Scores are based on one pass of an LLM judge and '
                            r'not yet double-scored by independent humans; agreement (Cohen\textquotesingle s '
                            r'$\kappa$, weighted $\kappa$) can only be calculated when the second-rater sheets '
                            r'are available. We therefore treat all scores as provisional.'))
        print('No completed human sheets: report says the human check is pending.')
        return

    judge_all = pd.read_csv(ROOT / 'data/scores_all_72.csv').set_index('blind_id')
    judge = judge_all.loc[key.set_index('rating_id').loc[ids].blind_id]
    judge.index = ids
    judge = judge.rename(columns={'contamination': 'contamination_flag', 'hallucination': 'hallucination_flag'})

    out, table = dict(raters=list(humans), n_designs=len(ids), comparisons={}), []
    pairs = [(a, humans[a], b, humans[b]) for a, b in combinations(humans, 2)]
    pairs += [(a, humans[a], 'LLM judge', judge) for a in humans]
    for na, a, nb, b in pairs:
        rows, mad = compare(a, b)
        out['comparisons'][f'{na} vs {nb}'] = dict(criteria=rows, mean_abs_total_difference=mad)
        table += [dict(comparison=f'{na} vs {nb}', **r) for r in rows]
    out['prompt_effect_human'] = effect = prompt_effect(list(humans.values()), key)
    (ROOT / 'results/agreement.json').write_text(json.dumps(out, indent=1))
    pd.DataFrame(table).to_csv(ROOT / 'results/agreement.csv', index=False)

    # LaTeX: one column per comparison, kappa and exact agreement per criterion
    names = list(out['comparisons'])
    short = []
    for na, _, nb, _ in pairs:
        short.append(tex_escape(f"{na.split()[0]} vs {nb.split()[0] if nb != 'LLM judge' else 'LLM'}"))
    lines = []
    for i, c in enumerate(CRIT + ['all six pooled']):
        cells = [out['comparisons'][n]['criteria'][i] for n in names]
        lines.append(LABEL.get(c, 'All pooled') + ' & ' +
                     ' & '.join(f"{fmt(x['kappa'])} ({100 * x['exact']:.0f}\\%)" for x in cells) + r' \\')
    table_tex = (r'\begin{table}[H]\centering\small\caption{Linear-weighted Cohen\textquotesingle s $\kappa$ '
                 r'(exact agreement) on ' + str(len(ids)) + r' designs. -- means $\kappa$ is undefined because '
                 r'both gave one value throughout.}\resizebox{\linewidth}{!}{\begin{tabular}{l' + 'c' * len(names) +
                 r'}\toprule Criterion & ' + ' & '.join(short) + r' \\ \midrule ' + ' '.join(lines) +
                 r' \bottomrule\end{tabular}}\end{table}')
    who = tex_escape(', '.join(humans))
    pooled = '; '.join(f"{s}: $\\kappa$={fmt(out['comparisons'][n]['criteria'][-1]['kappa'])}"
                       for s, n in zip(short, names))
    effect_text = (f"On the {effect['n_pairs']} matched pairs, the human-scored structured minus basic difference was "
                   f"{effect['mean']:+.2f} points (bootstrap 95\\% CI [{effect['lo']:.2f}, {effect['hi']:.2f}]; "
                   f"{effect['wins']} wins, {effect['ties']} ties, {effect['losses']} losses).")
    kind = 'between humans and against the LLM judge' if len(humans) > 1 else 'against the LLM judge only'
    write_tex(dict(
        HumanAbstract=f'{len(humans)} human rater(s) independently scored {len(ids)} of the designs '
                      f'(pooled agreement {pooled}); the other scores rest on the LLM judge.',
        HumanResults=f'{who} scored {len(ids)} designs independently with rubric v1.0, giving agreement {kind}. '
                     + effect_text + table_tex,
        HumanLimitation=f'Humans scored only {len(ids)} of 72 designs, so the other scores rest on the LLM judge; '
                        'six pairs give a wide interval, and criteria with little variation make $\\kappa$ unstable.'
                        + (' With one human rater, human--human reliability is unknown.' if len(humans) == 1 else '')))
    print(pd.DataFrame(table).to_string(index=False))
    print(effect_text)


if __name__ == '__main__':
    main()
