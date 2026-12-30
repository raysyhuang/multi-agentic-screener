import duckdb as d,pandas as pd,numpy as np,json
z=json.load(open('tr.json'))['chart']['result'][0]
b=pd.Series(z['indicators']['quote'][0]['close'],index=pd.to_datetime(z['timestamp'],unit='s').normalize()).loc[:'2026-12-28'].dropna()
print(b.iloc[[0,-1]],b.index.duplicated().sum())
m=pd.read_parquet('m.parquet')
P=d.sql("""select date,ticker,adj_close as tr,adj_close*exp(-sum(ln(1+coalesce(dividends,0)/close)) over(partition by ticker order by date)) as pr from 'x.parquet' where close>0""").df()
print(P.duplicated(['date','ticker']).sum())
ends={y:t.index[-1] for y,t in b.groupby(b.index.year)}
for col in ['pr','tr']:
 a=P.pivot(index='date',columns='ticker',values=col).reindex(b.index)
 a.to_pickle(col)
b.to_pickle('b')
