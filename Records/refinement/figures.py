from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
root=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':['Arial','DejaVu Sans'],'svg.fonttype':'none','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A5B2BE','axes.labelcolor':'#32465A','xtick.color':'#394C5B','ytick.color':'#394C5B','text.color':'#1B334B'})
df=pd.read_csv(root/'ndcg_by_seed.csv')
fig,ax=plt.subplots(2,2,figsize=(12.4,8.8))
fig.subplots_adjust(left=.17,right=.97,top=.793,bottom=.125,wspace=.49,hspace=.47)
for i,(d,title) in enumerate([('msdi','MSD-I with lyrics   ·   2,112 queries'),('onion','Onion features   ·   4,245 queries')]):
 a=ax[0,i]
 a.set_title(title,loc='left',fontsize=14,pad=14,weight='bold')
 for j,(key,lab,col,style) in enumerate([(d+'/mix','Feature + attention','#0F4D92','-'),(d,'Attention','#BB4E3C','--')]):
  r=df[df.model==key].groupby('k').ndcg.agg(['mean','std'])
  x=r.index.to_numpy();y=r['mean'].to_numpy();sd=r['std'].to_numpy()
  a.fill_between(x,y-sd,y+sd,color=col,alpha=.18,lw=0)
  a.plot(x,y,label=lab,color=col,ls=style,lw=2.1)
 a.set_xticks([1,5,10,15,20]);a.set_xlim(1,20);a.set_xlabel('Retrieval rank K');a.set_ylabel('NDCG@K')
 a.yaxis.set_major_formatter(FormatStrFormatter('%.2f'));a.yaxis.set_major_locator(MaxNLocator(5))
 a.grid(axis='y',color='#D8E2E9',lw=.7)
 b=ax[1,i]
 data=pd.read_csv(root/d/'inference_changes.csv')
 modes=['full','drop_audio','drop_lyrics','drop_visual','random_0.2','noise_0.3']
 labels=['All inputs','No audio','No lyrics','No cover' if not i else 'No video','Random drop','Noise']
 q=data.groupby('mode')['MAP@10'].agg(['mean','std']).loc[modes]
 for n,(avg,std) in enumerate(q.to_numpy()):
  b.barh(n,avg,color='#B64D39' if n==0 else '#589690',height=.63)
  b.errorbar(avg,n,xerr=std,fmt='none',ecolor='#233B51',capsize=3)
  b.text(avg+std+q['mean'].max()*.03,n,f'{avg:.3f}',va='center',fontsize=10)
 b.set_yticks(range(6),labels);b.invert_yaxis();b.set_xlim(0,q['mean'].max()*1.28)
 b.xaxis.set_major_locator(MaxNLocator(5));b.set_xlabel('MAP@10')
 b.set_title('Attention model at inference',loc='left',weight='bold',fontsize=12,pad=9)
fig.text(.04,.947,'Retrieval on two public feature sets',weight='bold',size=21)
fig.text(.04,.906,'New experiments with frozen test queries. Curves and bars show five-seed means. Shading and whiskers show one sample SD.',fontsize=11)
fig.legend(*ax[0,0].get_legend_handles_labels(),ncol=2,loc='upper left',bbox_to_anchor=(.031,.905),frameon=False)
fig.text(.04,.052,'MSD-I uses matching primary genres and Jaccard ≥ 0.5. Onion uses top-five tag Jaccard ≥ 0.4 and includes 418 queries without positives.',size=10)
fig.text(.04,.026,'Random drop probability 0.2. Gaussian noise SD 0.3. Different query populations and visual inputs preclude direct comparisons across columns.',size=10)
for fmt in ['svg','png']:fig.savefig(root/f'retrieval.{fmt}',dpi=300)
fig.savefig(root/'preview.png',dpi=95)
