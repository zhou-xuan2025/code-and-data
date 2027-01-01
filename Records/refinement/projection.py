"""Two independent illustrative projections on the same test items. No model selection."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import normalize
d=Path(__file__).resolve().parent/'msdi'
t=pd.read_csv(d/'alignment.csv')
t=t[t.split=='test'].reset_index(drop=True)
labels=list(t.genre.value_counts().index[:5])
mask=t.genre.isin(labels)
cols=['#0F4D92','#C45646','#078475','#8154A7','#C68012']
plt.rcParams.update({'font.family':['Arial','DejaVu Sans'],'svg.fonttype':'none','font.size':11})
fig,axes=plt.subplots(1,2,figsize=(11.6,5.7))
table=t.loc[mask,['track_id','genre']].copy()
for i,(path,legend) in enumerate([('retrained/concat','Concatenation'),('.','Attention')]):
 a=np.load(d/path/'seed_42/test_embeddings.npz')
 assert np.array_equal(t.track_id.to_numpy(),a['track_ids'])
 z=normalize(a['embeddings'][mask])
 with threadpool_limits(limits=1):
  coords=TSNE(n_components=2,random_state=42,perplexity=30,init='pca',learning_rate='auto',max_iter=1000,n_jobs=1).fit_transform(z)
 table[legend+'_x'],table[legend+'_y']=coords.T
 ax=axes[i]
 for k,color in zip(labels,cols):
  points=coords[table.genre==k]
  ax.scatter(*points.T,s=10,color=color,alpha=.65,edgecolors='none',label=f'{k} ({len(points)})')
 ax.set_title(legend,loc='left',weight='bold',fontsize=14)
 ax.set_xticks([]);ax.set_yticks([])
 for sp in ax.spines.values():sp.set_visible(False)
fig.subplots_adjust(left=.035,right=.975,bottom=.18,top=.79,wspace=.08)
fig.text(.035,.935,'MSD-I and musiXmatch   /   Test embeddings',size=18,color='#17324F',weight='bold')
fig.text(.035,.88,f'Independent t-SNE fits on the same {len(table):,} tracks from the five largest test genres. Seed 42.',size=11,color='#415569')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.075),ncol=5,frameon=False,markerscale=2)
fig.text(.035,.038,'New feature experiment. Positions and distances across panels are not comparable. No points selected by retrieval performance.',size=10,color='#526579')
table.to_csv(d/'tsne.csv',index=False)
for fmt in ['png','svg']:fig.savefig(d/f'tsne.{fmt}',dpi=300)
fig.savefig(d/'tsne_preview.png',dpi=95)
