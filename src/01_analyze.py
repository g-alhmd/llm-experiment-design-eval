"""Analysis of scored designs. Run: python -I src/01_analyze.py  (reads data/scores_all_72.csv)"""
import numpy as np, pandas as pd, json
from scipy import stats
rng=np.random.default_rng(20261211)
df=pd.read_csv('data/scores_all_72.csv')
crit=['datasets','baselines','metrics','data_split','statistics','reproducibility']
df['model_short']=df.model.map({'openai_gpt_6_2_sol':'Sol','openai_gpt_6_luna':'Luna'})
def boot_ci(x,B=10000):
    x=np.asarray(x,float); m=[rng.choice(x,len(x)).mean() for _ in range(B)]
    return np.percentile(m,[2.5,97.5])
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,c-h),min(1,c+h)
out={}
out['n']=len(df); out['mean_total']=df.total.mean(); out['sd_total']=df.total.std()
out['mean_total_ci']=list(boot_ci(df.total))
# per criterion
pc=[]
for c in crit:
    lo,hi=boot_ci(df[c]); pc.append(dict(criterion=c,mean=df[c].mean(),ci_lo=lo,ci_hi=hi,pct_full=(df[c]==2).mean()*100,n_zero=int((df[c]==0).sum()),n_one=int((df[c]==1).sum()),n_two=int((df[c]==2).sum())))
pd.DataFrame(pc).to_csv('results/criterion_summary.csv',index=False)
# paired comparisons: pair on paper x prompt x run (model contrast) and paper x model x run (prompt contrast)
def paired(factor,a,b,other):
    p=df.pivot_table(index=['paper_id']+other+['run'],columns=factor,values='total')
    d=(p[a]-p[b]).dropna().values
    # cluster bootstrap by paper (units = papers) to respect repeated obs
    pp=(p[a]-p[b]).dropna().groupby(level=0).mean().values
    cb=[rng.choice(pp,len(pp)).mean() for _ in range(10000)]
    try: w=stats.wilcoxon(d,zero_method='wilcox'); wp=w.pvalue
    except Exception: wp=np.nan
    # paired sign counts
    return dict(contrast=f'{a} - {b}',n_pairs=len(d),mean_diff=d.mean(),sd_diff=d.std(ddof=1),
        ci_run_lo=np.percentile([rng.choice(d,len(d)).mean() for _ in range(10000)],2.5),ci_run_hi=np.percentile([rng.choice(d,len(d)).mean() for _ in range(10000)],97.5),
        ci_paper_lo=np.percentile(cb,2.5),ci_paper_hi=np.percentile(cb,97.5),wilcoxon_p=wp,
        wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()))
cmp=[paired('model_short','Sol','Luna',['prompt']),paired('prompt','structured','basic',['model_short'])]
pd.DataFrame(cmp).to_csv('results/paired_contrasts.csv',index=False)
# per-criterion contrasts
cc=[]
for c in crit:
    for fac,a,b,oth in [('model_short','Sol','Luna',['prompt']),('prompt','structured','basic',['model_short'])]:
        p=df.pivot_table(index=['paper_id']+oth+['run'],columns=fac,values=c); d=(p[a]-p[b]).dropna()
        cc.append(dict(criterion=c,contrast=f'{a}-{b}',mean_diff=d.mean(),wins=int((d>0).sum()),losses=int((d<0).sum()),ties=int((d==0).sum())))
pd.DataFrame(cc).to_csv('results/criterion_contrasts.csv',index=False)
# cell means
g=df.groupby(['model_short','prompt']).total.agg(['mean','std','count']).reset_index(); g.to_csv('results/means_model_prompt.csv',index=False)
g2=df.groupby('paper_id').total.agg(['mean','std','count']).reset_index(); g2.to_csv('results/means_paper.csv',index=False)
g3=df.groupby(['model_short','prompt'])[crit].mean().reset_index(); g3.to_csv('results/criterion_by_condition.csv',index=False)
# repeatability: within-cell SD across the 3 runs
cell=df.groupby(['paper_id','model_short','prompt']).total.agg(['mean','std','min','max'])
out['mean_within_cell_sd']=cell['std'].mean(); out['frac_cells_identical']=(cell['max']==cell['min']).mean()
out['cells_range_ge2']=int(((cell['max']-cell['min'])>=2).sum())
# paper-level
# length vs score
r,p=stats.spearmanr(df.words,df.total); out['spearman_words_total']=[r,p]
# flags
k=int(df.contamination.sum()); out['contam']=[k,len(df)]+list(wilson(k,len(df)))
k=int(df.hallucination.sum()); out['halluc']=[k,len(df)]+list(wilson(k,len(df)))
# cost/latency
cs=df.groupby('model_short')[['cost','latency','output_tokens','words']].mean(); cs.to_csv('results/cost_latency.csv')
# total dist
out['total_counts']=df.total.value_counts().sort_index().to_dict()
# no-dataset-named rate
out['datasets_named_rate']=(df.datasets==2).mean()
named=df.groupby(['model_short','prompt']).datasets.apply(lambda s:(s==2).mean()).reset_index(); named.to_csv('results/datasets_named_rate.csv',index=False)
# which papers get named datasets
out['datasets_named_by_paper']=df.groupby('paper_id').datasets.apply(lambda s:(s==2).mean()).to_dict()
# hierarchical sensitivity: mixed model-free: paper-level means ranking
json.dump(out,open('results/summary.json','w'),indent=1,default=float)
print(json.dumps(out,indent=1,default=float))
for f in ['criterion_summary','paired_contrasts','means_model_prompt','means_paper','criterion_by_condition','criterion_contrasts','cost_latency','datasets_named_rate']:
    print('\n',f);print(pd.read_csv(f'results/{f}.csv').round(3).to_string())
