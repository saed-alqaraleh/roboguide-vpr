"""Generate the research overview from the released query and timing records."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from verify import read, ROOT

records = read('results/statistics/paired_predictions.csv')
cpu = read('results/cpu/cpu_summary.csv')
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.labelcolor': '#25374b', 'axes.edgecolor': '#94a3b8',
    'xtick.color': '#475569', 'ytick.color': '#475569',
    'axes.titleweight': 'bold', 'axes.titlecolor': '#172b43',
})
fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.4), layout='constrained')
for i, domain in enumerate(['indoor', 'nordland']):
    ks = sorted({int(r['k']) for r in records if r['domain'] == domain})
    lines = [('routing_positive', 'Routing & candidate coverage' if i == 0 else 'Routing coverage', '#214d80', 'D', '--'),
             ('candidate_positive', 'Candidate coverage', '#798596', 's', ':'),
             ('image_r3', 'Image-vector R@3', '#c45b2a', 'o', '-'),
             ('descriptor_r3', 'Router-descriptor R@3', '#14846a', 'o', '-')]
    for field, label, color, marker, style in lines:
        if i == 0 and field == 'candidate_positive':
            continue  # empirically coincident, shown by one trace
        vals = [100*np.mean([int(r[field]) for r in records if r['domain'] == domain and int(r['k']) == k]) for k in ks]
        ax[i].plot(ks, vals, marker=marker, label=label, color=color, linestyle=style, linewidth=2, markersize=5)
    ax[i].set(title=['Indoor room recognition', 'Seasonal frame retrieval'][i], xlabel='Active experts', ylabel='Percentage (%)', xticks=ks, ylim=(0, 105))
    ax[i].grid(axis='y', alpha=.2)
    ax[i].legend(fontsize=8, loc='lower left' if i == 0 else 'upper left', frameon=False)
ax[0].axvline(1,color='#94a3b8',alpha=.6,linewidth=1,zorder=0)
ax[0].annotate('95.96%', (1,95.96), xytext=(5,7), textcoords='offset points', color='#14846a', fontweight='bold')
ax[1].set_xlim(0.7,8.5)
ax[1].annotate('18.13%', (7,18.13),xytext=(5,0), textcoords='offset points', ha='left', va='center',color='#c45b2a',fontweight='bold')
ax[1].annotate('10.17%', (7,10.17),xytext=(5,0), textcoords='offset points',ha='left',va='center',color='#14846a',fontweight='bold')
ks = [int(r['k']) for r in cpu]
for field,label,color in [('end_to_end_ms_median','Median','#214d80'),('end_to_end_ms_p95','95th percentile','#c45b2a')]:
    ax[2].plot(ks,[float(r[field]) for r in cpu],label=label,marker='o',color=color,linewidth=2,markersize=5)
ax[2].set(title='Indoor CPU recognition',xlabel='Active experts',ylabel='Latency (ms)',xticks=ks,ylim=(0,4400))
ax[2].legend(fontsize=8,loc='upper left',frameon=False)
ax[2].grid(axis='y',alpha=.2)
ax[2].annotate('276.8 ms',(1,float(cpu[0]['end_to_end_ms_median'])),xytext=(3,-14),textcoords='offset points',color='#214d80',fontweight='bold')
out=ROOT/'outputs';out.mkdir(exist_ok=True)
fig.savefig(out/'operating_points.png',dpi=300,facecolor='white',metadata={'Software':'Matplotlib'})
fig.savefig(out/'operating_points.pdf',metadata={'Title':'RoboGuide operating points','Creator':'RoboGuide numerical replay','Author':None,'CreationDate':None,'ModDate':None})
