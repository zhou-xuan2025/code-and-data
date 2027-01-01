"""Derive separate supplementary track labels. Never feed held-out track annotations to the scorer."""
from freeze import root,out,digest
import json,sqlite3,unicodedata,re,zipfile
import pandas as pd,numpy as np
def normal(s):
 s=unicodedata.normalize('NFC',s).casefold().replace('-',' ')
 s=' '.join(s.split())
 return {'hiphop':'hip hop','r&b':'rnb','r & b':'rnb','rap':'rap','rhythm and blues':'rnb','rock n roll':'rock and roll','drum & bass':'drum and bass','synthpop':'synth pop'}.get(s,s)
def main():
 t=pd.read_csv(root/'refinement/msdi/alignment.csv')
 assert t.track_id.is_unique and t.artist_id.nunique()>0
 src=pd.read_csv(root/'refinement/sources.csv').set_index('file')
 for n in ['artists_json.zip','album_json.zip','unique_artists.txt']:
  assert digest(root/'work'/n)==src.loc[n,'sha256']
 vocab=set();entities={}
 for name in ['artists','album']:
  with zipfile.ZipFile(root/'work'/f'{name}_json.zip') as z:
   key=name.rstrip('s')
   for f in z.namelist():
    j=json.loads(z.read(f))
    genre=sorted(set(normal(s) for s in j[key+'_info'][key]['genres'] if s.strip()))
    vocab.update(genre)
    if key=='artist':entities[j['mbid']]=genre
 vocab.update(normal(s) for s in t.loc[t.in_fit,'genre'].unique())
 (out/'genre_vocabulary.txt').write_text('\n'.join(sorted(vocab))+'\n',encoding='utf8')
 mb={a[0]:a[1] for a in (line.split('<SEP>') for line in (root/'work/unique_artists.txt').read_text(encoding='utf8').splitlines())}
 artist=t[['artist_id']].drop_duplicates().copy()
 artist['mbid']=artist.artist_id.map(mb).fillna('')
 artist['artist_genres']=[json.dumps(entities.get(x,[])) for x in artist.mbid]
 artist.to_csv(out/'auxiliary_artist.csv',index=False)
 path=root/'round4/cache/tags.db'
 assert digest(path)==json.loads((out/'source.json').read_text())['sha256']
 con=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
 sql='SELECT g.tag,m.val FROM tids t JOIN tid_tag m ON t.rowid=m.tid JOIN tags g ON g.rowid=m.tag WHERE t.tid=? ORDER BY m.val DESC,g.tag'
 data=[]
 for row in t.itertuples():
  orig=con.execute(sql,(row.track_id,)).fetchall()
  d={}
  for k,v in orig:
   tag=normal(k)
   if tag in vocab and v>0:d[tag]=max(d.get(tag,0),v)
  tags=sorted(d,key=lambda k:(-d[k],k))[:3]
  data.append(dict(public_track_id=row.track_id,n_raw=len(orig),n_genre=len(d),source='Last.fm' if tags else 'CD2 fallback',tag_weights=json.dumps([[s,d[s]] for s in tags]),effective_tags=json.dumps(tags or [normal(row.genre)])))
 df=pd.DataFrame(data)
 df.to_csv(out/'supplementary_annotations.csv',index=False)
 for name,mask in [('fit',t.in_fit),('val',t.in_validation),('test',t.split=='test')]:
  print(name,len(df[mask]),df.n_genre[mask].clip(0,3).value_counts().to_dict(),df.effective_tags[mask].map(json.loads).map(len).mean(),flush=True)
 print('vocabulary',len(vocab))
if __name__=='__main__':main()
