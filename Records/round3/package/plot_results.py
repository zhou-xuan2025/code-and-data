"""Descriptive plots for the supplement."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from freeze import out
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none','text.color':'#173149','axes.edgecolor':'#D8E2E7','ytick.color':'#173149','xtick.color':'#4F6674'})
fig=plt.figure(figsize=(12,7.6),facecolor='white')
fig.text(.035,.934,'Retrieval on the fixed Music4All-Onion split',fontsize=20,weight='bold')
fig.text(.035,.886,'4,245 test tracks   /   397 artists   /   418 queries without positives retained   /   five encoder seeds',fontsize=11,color='#536979')
df=pd.read_csv(out/'onion_comparison.csv')
sub=pd.read_csv(out/'onion_subgroups.csv').query("group=='all'")
names=['Round 2 mixture','Reweighted cosine','Content reranker','Artist + album IDs','IDs + listening','Expanded reranker']
y=np.array([6,5,4,2,1,0])
for j,k in enumerate(['MAP@10','NDCG@10','P@10','Same artist']):
 ax=fig.add_axes([.24+j*.187,.23,.164,.542])
 ax.set_ylim(-.55,6.55)
 ax.set_xlim(0,1.12 if j==3 else .82)
 ax.set_title(k,loc='left',weight='bold',pad=14,fontsize=12)
 ax.set_yticks(y,labels=names if j==0 else ['']*6)
 ax.tick_params(axis='both',length=0,pad=7)
 ax.set_xticks([0,.5,1] if j==3 else [0,.3,.6])
 ax.grid(axis='x',color='#E1E9EA',linewidth=.8)
 ax.set_axisbelow(True)
 ax.spines[['left','right','top']].set_visible(False)
 vals=sub.same_artist_fraction.to_numpy() if j==3 else df[k].to_numpy()
 for i,(v,b) in enumerate(zip(vals,y)):
  color=('#14776C' if i<3 else '#AC4F22') if j<3 else '#607889'
  ax.barh(b,v,height=.41,color=color)
  ax.text(v+.022,b,f'{v:.1%}' if j==3 else f'{v:.3f}',va='center',fontsize=9.5,weight='bold' if i in [2,5] else 'normal')
fig.text(.035,.798,'CONTENT ONLY',weight='bold',color='#14776C')
fig.text(.035,.485,'EXTRA INPUTS',weight='bold',color='#AC4F22')
fig.text(.035,.115,'Same artist = share of top-10 neighbors by the query artist. Scores are means across all queries and seeds.',fontsize=10)
fig.text(.035,.070,'The expanded model uses entity annotations and listening data. See onion_comparison.csv for standard deviations.',color='#536979',fontsize=10)
for ext in ['svg','png']:fig.savefig(out/f'onion_results.{ext}',dpi=160)
fig.savefig(out.parent/'preview.png',dpi=91)
