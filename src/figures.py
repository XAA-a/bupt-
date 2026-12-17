"""Generate diagnostic figures and a summary table from experiment outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
COLORS={'dpo':'#0072B2','anchor':'#D55E00','shift':'#009E73'}
NAMES={'dpo':'DPO','anchor':'DPO + NLL','shift':'DPO-Shift'}
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.titlesize':10,'axes.labelsize':9,
                     'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,
                     'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight',
                     'mathtext.fontset':'stix','pdf.fonttype':42})

def save(fig,name):
    (ROOT/"figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT/f'figures/{name}.pdf')
    fig.savefig(ROOT/f'figures/{name}.png',dpi=180)
    plt.close(fig)

def main():
    runs=pd.read_csv(ROOT/'results/runs.csv')
    primary=runs[runs.block=='primary']
    counter=pd.read_csv(ROOT/'results/counterfactual.csv')
    fig,axes=plt.subplots(1,3,figsize=(7,2.15))
    # One trained trajectory, exactly the same probabilities in every reward world.
    g=counter[(counter.feature=='coupled')&(counter.method=='dpo')]
    p=g[g.counterfactual_world=='graded']
    axes[0].plot(p.step,p.p0,label='$p_0$ (preferred)',color='#0072B2')
    axes[0].plot(p.step,p.p1,label='$p_1$ (rejected)',color='#D55E00')
    axes[0].plot(p.step,p[['p2','p3','p4','p5']].sum(axis=1),label='Unobserved mass',color='#009E73')
    axes[0].set(title='Identical policy',xlabel='Update',ylabel='Probability');axes[0].legend(frameon=False,fontsize=7)
    for world,label,color in [('single','Single good','#D55E00'),('multi','Multiple good','#0072B2'),('graded','Graded','#009E73')]:
        d=g[g.counterfactual_world==world]
        axes[1].plot(d.step,d.reward-d.reward.iloc[0],label=label,color=color)
    axes[1].axhline(0,color='.6',lw=.6); axes[1].set(title='Reward consequences',xlabel='Update',ylabel='Expected reward change');axes[1].legend(frameon=False,fontsize=6.6,loc='center left',bbox_to_anchor=(.363,.397),handlelength=1.2)
    for method in COLORS:
        d=counter[(counter.feature=='coupled')&(counter.method==method)&(counter.counterfactual_world=='graded')]
        axes[2].plot(d.step,d.p0,color=COLORS[method],label=NAMES[method])
    axes[2].set(title='Fixed corrections',xlabel='Update',ylabel='Preferred probability');axes[2].legend(frameon=False,fontsize=7)
    fig.tight_layout();save(fig,'counterfactual')
    fig,axes=plt.subplots(3,3,figsize=(7,5.1),sharex=True)
    for row,world in enumerate(['single','multi','graded']):
        for col,feature in enumerate(['independent','coupled','low']):
            ax=axes[row,col]
            for j,method in enumerate(COLORS):
                means=[];stds=[]
                for cov in ['single','exclude2','full']:
                    d=primary[(primary.reward_world==world)&(primary.feature==feature)&(primary.coverage==cov)&(primary.flip==0)&(primary.method==method)]
                    means.append(d.reward.mean());stds.append(d.reward.std(ddof=1))
                ax.errorbar(np.arange(3)+(j-1)*.07,means,yerr=stds,fmt='o-',ms=3,lw=1,capsize=2,color=COLORS[method],label=NAMES[method])
            if row==0:ax.set_title(feature)
            if col==0:ax.set_ylabel(world+'\nExpected reward')
            ax.set_xticks(range(3),['1 edge','Exclude 2','Full'])
            if row==2:ax.set_xlabel('Comparison coverage')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.025))
    fig.tight_layout();save(fig,'primary')
    fig,axes=plt.subplots(1,3,figsize=(7,2.2))
    controls=runs[runs.block=='geometry']
    for a,style in [(1.,'--'),(2.,'-')]:
        for method in COLORS:
            d=controls[(controls.a==a)&(controls.method==method)&(controls.coverage=='single')]
            agg=d.groupby('rho')[['p0','reward']].mean()
            axes[0].plot(agg.index,agg.p0,style,color=COLORS[method],marker='o',ms=3,label=f'{NAMES[method]}, a={a:g}')
    axes[0].axhline(1/6,color='.5',lw=.6);axes[0].set(xlabel=r'Feature correlation $\rho$',ylabel='Final preferred probability',title='Matched feature scale')
    for feature,marker in [('independent','o'),('coupled','s'),('low','^')]:
        for method in COLORS:
            d=primary[(primary.reward_world=='graded')&(primary.feature==feature)&(primary.coverage=='full')]
            agg=d.groupby('flip').reward.agg(['mean','std'])
            axes[1].plot(agg.index+(list(COLORS).index(method)-1)*.003,agg['mean'],color=COLORS[method],marker=marker,ms=3,label=f'{feature}: {NAMES[method]}')
    axes[1].set_xticks([0,.1,.2]);axes[1].set(xlabel='Extra label-flip probability',ylabel='Expected reward',title='Full comparison graph')
    for method in COLORS:
        d=runs[(runs.block=='reference')&(runs.feature=='coupled')&(runs.coverage=='single')&(runs.method==method)]
        agg=d.groupby('good_mass_ref').reward.agg(['mean','std'])
        axes[2].errorbar(agg.index,agg['mean'],yerr=agg['std'],color=COLORS[method],marker='o',ms=3,capsize=2,label=NAMES[method])
    axes[2].set(xlabel='Reference good-set mass',ylabel='Expected reward',title='Reference sensitivity')
    from matplotlib.lines import Line2D
    fig.tight_layout()
    handles = [Line2D([],[],color=COLORS[m],label=NAMES[m]) for m in COLORS]
    handles += [Line2D([],[],color='.25',ls=style,label=f'a = {a}') for a,style in [(1,'--'),(2,'-')]]
    fig.legend(handles=handles, ncol=5, loc='upper center', bbox_to_anchor=(.5,.02),
               fontsize=8, frameon=False, columnspacing=1.6)
    save(fig,'controls')
    # Principal readable table: graded reward, zero flips; one row per feature/coverage.
    table=[]
    for feature in ['independent','coupled','low']:
        for cov in ['single','exclude2','full']:
            for method in COLORS:
                d=primary[(primary.reward_world=='graded')&(primary.feature==feature)&(primary.coverage==cov)&(primary.flip==0)&(primary.method==method)]
                table.append(dict(feature=feature,coverage=cov,method=method,mean=d.reward.mean(),std=d.reward.std(ddof=1),n=len(d)))
    pd.DataFrame(table).to_csv(ROOT/'results/primary_table.csv',index=False)
    # Print only selected, prespecified representative comparisons for factual writing.
    print('DETERMINISTIC FINAL\n',counter[(counter.step==2000)&(counter.feature=='coupled')][['method','counterfactual_world','reward','p0','p1','probe_margin','kl']].to_string(index=False))
    print('GRADED PRIMARY\n',pd.DataFrame(table).to_string(index=False))
    print('DESCRIPTIVE PRIMARY\n',primary.groupby('method')[['reward','delta_p0','delta_reward','ideal_gap','kl']].mean().to_string())
    for feature in ['independent','coupled','low']:
        g=primary[(primary.feature==feature)&(primary.reward_world=='graded')&(primary.flip==0)]
        print('P0',feature,g.groupby(['coverage','method']).p0.mean().to_dict())

if __name__=='__main__': main()
