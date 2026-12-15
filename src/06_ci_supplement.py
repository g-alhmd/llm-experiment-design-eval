"""Extra 95% intervals for the key results (added after supervisor feedback). Run: python -I src/06_ci_supplement.py
Writes results/ci_supplement.json. Percentile bootstrap, 10,000 resamples, seed 20261215; Wilson for proportions."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(20261215); B = 10000
C = ['datasets', 'baselines', 'metrics', 'data_split', 'statistics', 'reproducibility']
df = pd.read_csv(ROOT / 'data/scores_all_72.csv')
df['m'] = df.model.map({'openai_gpt_6_2_sol': 'Sol', 'openai_gpt_6_luna': 'Luna'})
def bci(d):
    d = np.asarray(d, float); b = rng.choice(d, (B, len(d))).mean(axis=1); return [float(x) for x in np.percentile(b, [2.5, 97.5])]
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0, c - h)), float(min(1, c + h))]
out = {}
def paired(col, fac, a, b, other):
    p = df.pivot_table(index=['paper_id'] + other + ['run'], columns=fac, values=col); return (p[a] - p[b]).dropna().values
out['criterion_contrasts'] = {c: {'structured-basic': [float(paired(c, 'prompt', 'structured', 'basic', ['m']).mean()), *bci(paired(c, 'prompt', 'structured', 'basic', ['m']))],
                                  'Sol-Luna': [float(paired(c, 'm', 'Sol', 'Luna', ['prompt']).mean()), *bci(paired(c, 'm', 'Sol', 'Luna', ['prompt']))]} for c in C}
g = {}
for p_, s in df.groupby('paper_id'):
    d = paired('total', 'prompt', 'structured', 'basic', ['m']); 
    pv = s.pivot_table(index=['m', 'run'], columns='prompt', values='total'); d = (pv.structured - pv.basic).values
    g[p_] = [float(d.mean()), *bci(d), len(d)]
out['paper_gain'] = g
out['overall_mean'] = [float(df.total.mean()), *bci(df.total)]
out['perfect_designs'] = [int((df.total == 12).sum()), wilson(int((df.total == 12).sum()), 72)]
named = df.assign(n2=(df.datasets == 2))
out['datasets_full_marks'] = {pr: [int(s.n2.sum()), len(s), wilson(int(s.n2.sum()), len(s))] for pr, s in named.groupby('prompt')}
rho = stats.spearmanr(df.words, df.total)[0]
idx = rng.integers(0, 72, (B, 72)); bs = [stats.spearmanr(df.words.values[i], df.total.values[i])[0] for i in idx[:5000]]
out['spearman_words_total'] = [float(rho), *[float(x) for x in np.percentile(bs, [2.5, 97.5])]]
lat = paired('latency', 'm', 'Sol', 'Luna', ['prompt']); cost = paired('cost', 'm', 'Sol', 'Luna', ['prompt'])
out['latency_diff_sol_minus_luna'] = [float(lat.mean()), *bci(lat)]; out['cost_diff_sol_minus_luna'] = [float(cost.mean()), *bci(cost)]
out['cost_per_design'] = {m: [float(s.cost.mean()), *bci(s.cost)] for m, s in df.groupby('m')}
(ROOT / 'results/ci_supplement.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
