"""Make the matched-cycle comparison and the complete graph diagnostic table."""
import csv
import numpy as np
import pandas as pd
from .figures import plt, save
from .graph_suite import graph, OUT

def main():
    df = pd.read_csv(OUT/'runs.csv')
    summary = pd.read_csv(OUT/'summary.csv')
    names = ['pair', 'path', 'star', 'cycle', 'split']
    with (OUT/'table.csv').open('w', encoding='utf8', newline='') as stream:
        writer = csv.writer(stream)
        methods = ['probe', 'centered', 'oracle', 'wide']
        writer.writerow(['graph', 'runs', 'losses'] +
                        [f'{key}_{stat}' for key in methods for stat in ('errors', 'calls')])
        for name in names + ['all']:
            g = df if name == 'all' else df[df.graph == name]
            row = [name, len(g), (g.reward_change < 0).sum()]
            for key in methods:
                row.extend([g[key+'_error'].sum(), (g[key] != 0).sum()])
            writer.writerow(row)
    fig = plt.figure(figsize=(7., 2.36))
    grid = fig.add_gridspec(1, 3, width_ratios=[.88,1.2,1.16], wspace=.5)
    ax, bx, cx = [fig.add_subplot(grid[i]) for i in range(3)]
    blue, orange, gray = '#0072B2', '#BB4C00', '#546270'
    for a, label in zip((ax,bx,cx), ['(a) Comparisons', '(b) Width difference', '(c) Split, six actions']):
        a.set_title(label, fontsize=9.4, loc='left', pad=8)
    ax.set(xlim=(-1.6,1.6), ylim=(-2.35,2.2))
    ax.axis('off')
    for name, y, title in [('cycle',1.26,'One cycle'), ('split',-.95,'Two cycles')]:
        xy = np.array([[-1.3,0],[-.58,.59],[.58,.59],[1.3,0],[.58,-.59],[-.58,-.59]])
        if name == 'split':
            xy = np.array([[-.36,.53],[-1.37,0],[-.36,-.53],[.36,.53],[1.37,0],[.36,-.53]])
        xy[:,1] += y
        if name == 'split':
            ax.plot(*xy[[0,3]].T, color=orange, ls=':', lw=1.6)
        for i, j in graph(6, name):
            ax.plot(*xy[[i,j]].T, lw=1.3, color=gray)
        ax.scatter(*xy.T, color=[blue]*3+[orange]*3, s=22, zorder=3)
        ax.text(0, y-.94, title, ha='center', va='center', fontsize=8)
    for kind, c, marker, offset in [('independent',blue,'o',-.08),('coupled',orange,'s',.08)]:
        g = summary[(summary.graph=='split') & (summary.feature==kind)].sort_values('n')
        v = g.width_minus_cycle
        bx.errorbar(np.arange(3)+offset, v, yerr=[v-g.low,g.high-v], label=kind.capitalize(),
                    fmt=marker, color=c, capsize=2, ms=4, lw=1.2)
    bx.set_yscale('log')
    bx.set_xticks(range(3),[6,20,50])
    bx.set(xlabel='Actions', xlim=(-.38,2.38), ylim=(.00045, .6))
    bx.legend(loc='lower left',fontsize=7.1,frameon=False, borderaxespad=.1, handletextpad=.2)
    bx.grid(axis='y',alpha=.24)
    g = df.query("n == 6 and graph == 'split' and feature == 'coupled'").sort_values('lower')
    cx.axvline(0,ls='--',lw=.8,color='#333333')
    for i, row in enumerate(g.itertuples()):
        c = blue if row.oracle else gray
        cx.plot([row.lower,row.upper], [i,i], lw=1.25, color=c)
        cx.scatter(row.reward_change,i,s=10,c=orange, zorder=3)
    cx.set(xlabel='Reward change', yticks=[], ylabel='20 paired datasets', ylim=(-1,20))
    cx.spines['left'].set_visible(False)
    save(fig, 'graph')


if __name__ == '__main__':
    main()
