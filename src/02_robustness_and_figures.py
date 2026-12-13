"""Robustness checks + figures. Run after 01_analyze.py: python -I src/02_robustness_and_figures.py"""
import numpy as np, pandas as pd, json
import statsmodels.formula.api as smf
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
rng=np.random.default_rng(7)
df=pd.read_csv('data/scores_all_72.csv')
df['model_short']=df.model.map({'openai_gpt_6_2_sol':'Sol','openai_gpt_6_luna':'Luna'})
crit=['datasets','baselines','metrics','data_split','statistics','reproducibility']
df['total_no_datasets']=df.total-df.datasets
res={}
def pdiff(col):
    p=df.pivot_table(index=['paper_id','model_short','run'],columns='prompt',values=col); d=(p.structured-p.basic)
    bs=[rng.choice(d.values,len(d)).mean() for _ in range(10000)]
    return dict(mean=d.mean(),lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5),n=len(d))
res['prompt_effect_total']=pdiff('total'); res['prompt_effect_without_datasets']=pdiff('total_no_datasets')
# per-paper prompt effect (6 papers x 6 pairs)
p=df.pivot_table(index=['paper_id','model_short','run'],columns='prompt',values='total'); d=(p.structured-p.basic).reset_index(); d['diff']=d[0] if 0 in d else d.structured-d.basic
pp=d.groupby('paper_id')['diff'].mean(); res['prompt_effect_by_paper']=pp.round(3).to_dict(); res['papers_with_positive_effect']=int((pp>0).sum())
# length-adjusted OLS with cluster-robust SE by paper
m=smf.ols('total ~ C(prompt) + C(model_short) + words',df).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(df.paper_id)[0]})
res['ols']={k:dict(coef=float(m.params[k]),lo=float(m.conf_int().loc[k,0]),hi=float(m.conf_int().loc[k,1]),p=float(m.pvalues[k])) for k in m.params.index}
# within-prompt length correlation
from scipy import stats
res['spearman_words_total_within_prompt']={pr:list(stats.spearmanr(g.words,g.total)) for pr,g in df.groupby('prompt')}
# Fisher exact for dataset naming
tab=pd.crosstab(df.prompt,df.datasets==2); res['fisher_datasets_named']=list(stats.fisher_exact(tab))
res['named_counts']=tab.to_dict()
# score ceiling
res['share_total_ge_11']=float((df.total>=11).mean())
# error taxonomy counts: criteria with score<2
tax={c:int((df[c]<2).sum()) for c in crit}; res['criterion_shortfalls']=tax
json.dump(res,open('results/robustness.json','w'),indent=1,default=float)
print(json.dumps(res,indent=1,default=float))
# ---- Figures
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans'})
col={'basic':'#8a8f98','structured':'#1f6fb2'}
# Fig1: total by model x prompt with CI
fig,ax=plt.subplots(figsize=(3.4,2.6))
xs=[];k=0
for mi,mn in enumerate(['Luna','Sol']):
    for pi,pr in enumerate(['basic','structured']):
        g=df[(df.model_short==mn)&(df.prompt==pr)].total.values
        x=mi+(pi-0.5)*0.36
        bs=np.percentile([rng.choice(g,len(g)).mean() for _ in range(10000)],[2.5,97.5])
        ax.scatter(np.full(len(g),x)+rng.uniform(-0.06,0.06,len(g)),g+rng.uniform(-.08,.08,len(g)),s=7,color=col[pr],alpha=.35,lw=0)
        ax.errorbar(x,g.mean(),yerr=[[g.mean()-bs[0]],[bs[1]-g.mean()]],fmt='o',color='k',mfc=col[pr],ms=6,capsize=3,lw=1.2)
ax.set_xticks([0,1]);ax.set_xticklabels(['GPT-6 Luna','GPT-6.2 Sol']);ax.set_ylabel('Design score (0-12)');ax.set_ylim(7.5,12.5)
from matplotlib.lines import Line2D
ax.legend([Line2D([0],[0],marker='o',color='w',mfc=col[k],ms=6) for k in col],['basic','structured'],frameon=False,loc='lower right',fontsize=8)
ax.spines[['top','right']].set_visible(False);plt.tight_layout();plt.savefig('figures/fig_total_by_condition.pdf');plt.savefig('figures/fig_total_by_condition.png',dpi=300);plt.close()
# Fig2: criterion means basic vs structured
fig,ax=plt.subplots(figsize=(3.4,2.6))
names=['Datasets','Baselines','Metrics','Split','Statistics','Reprod.']
for i,pr in enumerate(['basic','structured']):
    vals=[];err=[]
    for c in crit:
        g=df[df.prompt==pr][c].values; bs=np.percentile([rng.choice(g,len(g)).mean() for _ in range(5000)],[2.5,97.5])
        vals.append(g.mean());err.append([g.mean()-bs[0],bs[1]-g.mean()])
    xx=np.arange(6)+(i-0.5)*0.38
    ax.bar(xx,vals,0.36,color=col[pr],yerr=np.array(err).T,capsize=2,error_kw={'lw':.8},label=pr)
ax.set_xticks(range(6));ax.set_xticklabels(names,rotation=30,ha='right');ax.set_ylim(0,2.45);ax.set_yticks([0,0.5,1,1.5,2]);ax.set_ylabel('Mean criterion score (0-2)')
ax.legend(frameon=False,fontsize=8,loc='upper left',ncol=2);ax.spines[['top','right']].set_visible(False);plt.tight_layout();plt.savefig('figures/fig_criteria_by_prompt.pdf');plt.savefig('figures/fig_criteria_by_prompt.png',dpi=300);plt.close()
# Fig3 (slides): per-paper means by prompt
fig,ax=plt.subplots(figsize=(5,2.6))
g=df.groupby(['paper_id','prompt']).total.mean().unstack()
for i,pr in enumerate(['basic','structured']):
    ax.bar(np.arange(6)+(i-.5)*.38,g[pr],.36,color=col[pr],label=pr)
ax.set_xticks(range(6));ax.set_xticklabels(g.index);ax.set_ylim(7,12.3);ax.set_ylabel('Mean score (0-12)');ax.legend(frameon=False,fontsize=8,ncol=2,loc='upper left');ax.spines[['top','right']].set_visible(False);plt.tight_layout();plt.savefig('figures/fig_paper_by_prompt.png',dpi=300);plt.close()

# ---- Leave-one-paper-out check on the prompt effect
p=df.pivot_table(index=['paper_id','model_short','run'],columns='prompt',values='total');d=p.structured-p.basic
loo={k:float(d[d.index.get_level_values('paper_id')!=k].mean()) for k in sorted(df.paper_id.unique())}
res['leave_one_paper_out']=loo
json.dump(res,open('results/robustness.json','w'),indent=1,default=float)
print('leave-one-paper-out:',{k:round(v,2) for k,v in loo.items()})
