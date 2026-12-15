"""Direct human-vs-LLM agreement with 95% CIs, using the rating-ID crosswalk (data/human_subset_key.csv).
Run: python -I src/05_human_llm_agreement.py   -> results/human_llm_agreement.{json,csv}
Resampling unit = design (12 designs, each with 6 criterion scores), 10,000 resamples, seed 20261215.
Rater names are read from the sheets as submitted; this script never edits a sheet."""
import json
from pathlib import Path
import numpy as np, pandas as pd, openpyxl
from sklearn.metrics import cohen_kappa_score
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
C = ['datasets', 'baselines', 'metrics', 'data_split', 'statistics', 'reproducibility']
rng = np.random.default_rng(20261215)
B = 10000

key = pd.read_csv(ROOT / 'data/human_subset_key.csv')
llm = pd.read_csv(ROOT / 'scoring/llm_judge/llm_judge_scores_all_72.csv').set_index('blind_id')
L = llm.loc[key.blind_id, C].copy(); L.index = key.rating_id
assert key.experiment_id.is_unique and set(key.blind_id) <= set(llm.index)

def sheet(r):
    wb = openpyxl.load_workbook(ROOT / f'scoring/human_ratings/rating_sheet_rater_{r}.xlsx', data_only=True)
    rows = list(wb['ratings'].iter_rows(values_only=True))
    d = pd.DataFrame(rows[1:], columns=rows[0]).set_index('rating_id').loc[key.rating_id]
    return str(wb['rater']['B1'].value), d[C].astype(int)
nameA, A = sheet('A'); nameB, Bh = sheet('B')

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)

def kap(x, y):
    if len(set(x) | set(y)) < 2: return np.nan
    return cohen_kappa_score(x, y, labels=[0, 1, 2], weights='linear')

def stat_set(x, y):
    """x, y: DataFrames (12 designs x 6 criteria). Returns dict of point estimates."""
    xv, yv = x.values.ravel(), y.values.ravel()
    tx, ty = x.sum(axis=1).values, y.sum(axis=1).values
    return dict(exact=(xv == yv).mean(), kappa_lw=kap(xv, yv), kappa_unw=(cohen_kappa_score(xv, yv) if len(set(xv)|set(yv))>1 else np.nan),
                mean_diff_total=(tx - ty).mean(), mad_total=np.abs(tx - ty).mean())

def boot(x, y, fn):
    n = len(x); vals = []
    for _ in range(B):
        i = rng.integers(0, n, n); vals.append(fn(x.iloc[i], y.iloc[i]))
    return vals

def summarise(name, x, y):
    out = dict(comparison=name, n_designs=len(x), n_pairs=x.size)
    pt = stat_set(x, y)
    bs = {k: [] for k in pt}
    for _ in range(B):
        i = rng.integers(0, len(x), len(x)); s = stat_set(x.iloc[i], y.iloc[i])
        for k in pt: bs[k].append(s[k])
    for k, v in pt.items():
        arr = np.array(bs[k], float); arr = arr[~np.isnan(arr)]
        lo, hi = (np.percentile(arr, [2.5, 97.5]) if len(arr) > 0.5 * B else (np.nan, np.nan))
        out[k] = v; out[k + '_lo'] = lo; out[k + '_hi'] = hi
    k_ = int((x.values == y.values).sum()); out['exact_n'] = k_
    out['exact_wilson_lo'], out['exact_wilson_hi'] = wilson(k_, x.size)
    out['mean_total_x'] = x.sum(axis=1).mean(); out['mean_total_y'] = y.sum(axis=1).mean()
    out['spearman_totals'] = float(stats.spearmanr(x.sum(axis=1), y.sum(axis=1))[0])
    return out

res = [summarise(f'{nameA} (sheet A) vs LLM judge', A, L),
       summarise(f'{nameB} (sheet B) vs LLM judge', Bh, L),
       summarise('sheet A vs sheet B', A, Bh)]
mean_h = (A + Bh) / 2
# per-criterion exact agreement human vs LLM with Wilson CI (24 pairs = 12 designs x 2 sheets)
percrit = []
for c in C:
    k = int((A[c] == L[c]).sum() + (Bh[c] == L[c]).sum()); n = 2 * len(L)
    lo, hi = wilson(k, n)
    percrit.append(dict(criterion=c, human_mean=float((A[c] + Bh[c]).mean() / 2), llm_mean=float(L[c].mean()),
                        exact=f'{k}/{n}', wilson_lo=lo, wilson_hi=hi,
                        kappa_lw_A=kap(A[c], L[c]), kappa_lw_B=kap(Bh[c], L[c])))
cells = [(r, c, int(A.loc[r, c]), int(Bh.loc[r, c]), int(L.loc[r, c])) for r in L.index for c in C
         if not (A.loc[r, c] == Bh.loc[r, c] == L.loc[r, c])]
# how unusual would 72/72 + 71/72 be if the sheets were independent noisy copies of the judge?
# benchmark: per-criterion marginal chance agreement (what independent raters with these marginals would match by luck)
chance = np.mean([sum((A[c] == v).mean() * (L[c] == v).mean() for v in (0, 1, 2)) for c in C])
out = dict(note='resampling unit = design; B=10000; seed 20261215', raters_in_files=[nameA, nameB],
           comparisons=res, per_criterion=percrit, discordant_cells=cells,
           chance_expected_exact_from_marginals=float(chance),
           llm_subset_mean_total=float(L.sum(axis=1).mean()), llm_all72_mean_total=float(llm[C].sum(axis=1).mean()))
(ROOT / 'results/human_llm_agreement.json').write_text(json.dumps(out, indent=1, default=float))
pd.DataFrame(res).to_csv(ROOT / 'results/human_llm_agreement.csv', index=False)
pd.DataFrame(percrit).to_csv(ROOT / 'results/human_llm_agreement_by_criterion.csv', index=False)
print(json.dumps(out, indent=1, default=float))
