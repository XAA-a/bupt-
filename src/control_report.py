"""Complete readable control tables, preserving every requested configuration."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/'results/runs.csv')
blocks=['geometry','lr','reference','equal_edges','unnormalized','beta','lambda','shift']
vary=dict(geometry=['rho','a'],lr=['lr'],reference=['good_mass_ref'],equal_edges=['n_comparisons'],unnormalized=['normalized'],beta=['beta'],lambda_=['lam'],shift=['shift'])
lines=['# Complete control outcomes','',
       'All values are final-iterate mean ± sample standard deviation across twenty datasets. Controls use graded rewards and zero extra flips. These tables show all requested settings; repeated baseline reductions are intentional. Full per-action, entropy, cross-entropy and objective results are in results/summary.csv.','']
for block in blocks:
    g=df[df.block==block]
    keys=['feature','coverage']+vary['lambda_' if block=='lambda' else block]+['method']
    agg=g.groupby(keys,dropna=False).agg(n=('seed','size'),reward_mean=('reward','mean'),reward_std=('reward','std'),p0_mean=('p0','mean'),kl_mean=('kl','mean'),J_mean=('objective','mean')).reset_index()
    lines.extend(['## '+block,'','| '+' | '.join(keys+['n','Reward mean ± SD','p0','KL','J'])+' |','|'+'|'.join(['---']*(len(keys)+5))+'|'])
    for _,row in agg.iterrows():
        values=[str(row[k]) for k in keys]+[str(row['n']),f"{row.reward_mean:.6f} ± {row.reward_std:.6f}",f'{row.p0_mean:.6f}',f'{row.kl_mean:.6f}',f'{row.J_mean:.6f}']
        lines.append('| '+' | '.join(values)+' |')
    lines.append('')
(ROOT/'results/CONTROL_REPORT.md').write_text('\n'.join(lines),encoding='utf8')
print('Complete control report written')
