from calc import *
import os
ns=[1,2,3,5,10,50]
A={k:pd.read_pickle(k) for k in ('pr','tr')}
out={}; holdings=[]; history=[]; diag=[]
for name,col,partial,delay,fix in [('Chart', 'pr',1,0,1),('Price','pr',1,0,1),('TR','tr',1,0,1),('Full','tr',0,1,0),('Delay','tr',1,1,1),('Raw','pr',1,0,0)]:
 a=A[col];paths=[]
 for y in range(1990,2027):
  s,e,f=map(ends.get,[y-2,y-1,y])
  u=m[m.date==m.date[m.date<=e].max()].ticker
  t=a.loc[s:e].reindex(columns=u)
  r=(t.iloc[-1]/(t.bfill().iloc[0] if partial else t.iloc[0])-1)
  if fix and y==2001:r['DYN-201804']=3.61
  r=r.dropna().sort_values(ascending=False).iloc[:50]
  if name=='Chart' and y==1994:r=r.iloc[[1,2,0]+list(range(3,50))]
  i=b.index.get_loc(e)+delay;j=min(b.index.get_loc(f)+delay,len(b)-1)
  h=a.loc[b.index[i]:b.index[j],r.index].copy()
  if 'S-202004' in h and y==2013:
   ix=h.index>='2013-07-11';k='S-202004';h.loc[ix,k]=h.loc[ix,k]*0.261744048+5.647658*h.loc['2013-07-10',k]/7.18
  if name=='Price' and y>=1993:
   for k in h.columns[:10]:
    if h[k].isna().any():diag.append((y,k,str(h[k].last_valid_index())[:10]))
    if h[k].pct_change(fill_method=None).abs().max()>.65:print('jump',y,k,h[k].pct_change(fill_method=None).abs().max())
  if h.iloc[0].isna().any():print('dead',name,y,list(h.columns[h.iloc[0].isna()]))
  z=(h.ffill()/h.iloc[0]).fillna(1)
  p=pd.DataFrame({str(n):z.iloc[:,:n].mean(axis=1) for n in ns})
  for rank,k in enumerate(r.index[:10]):
   holdings.append([name,y,rank+1,k,r[k],z[k].iloc[-1]-1,str(h[k].last_valid_index())[:10]])
  if paths:p=p*paths[-1].iloc[-1];p=p.iloc[1:]
  paths.append(p)
 nav=pd.concat(paths);nav['SPTR']=b.reindex(nav.index)/b[nav.index[0]]
 out[name]=nav
 print(name)
 for lo,hi in [(1993,2026),(1993,2025),(2000,2011),(2012,2026),(1990,2026)]:
  g=nav.loc[ends[lo-1]:ends[hi]];g=g/g.iloc[0]
  ann=g.groupby(g.index.year).last().pct_change().iloc[1:];dd=g/g.cummax()-1
  st=pd.DataFrame({'x':g.iloc[-1],'CAGR':g.iloc[-1]**(1/len(ann))-1,'MDD':dd.min(),'positive':(ann>0).sum(),'beat':ann.gt(ann.SPTR,axis=0).sum(),'bottom':dd.idxmin().astype(str),'peak':[g.loc[:dd[c].idxmin(),c].idxmax().strftime('%Y-%m-%d') for c in g]})
  if lo==1993 and hi==2026:print(st.round(4).to_string());ann.to_csv(name+'.csv')
  history.append(st.assign(mode=name,start=lo,end=hi))
print(diag)
pd.concat(history).to_csv('stats.csv')
pd.DataFrame(holdings,columns=['mode','year','rank','ticker','prior','ret','last']).to_csv('hold.csv',index=False)
pd.concat(out,axis=1).to_csv('nav.csv',float_format='%.10g')
