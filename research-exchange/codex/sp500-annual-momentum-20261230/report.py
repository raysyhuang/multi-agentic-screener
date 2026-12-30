import pandas as pd,numpy as np
s=pd.read_csv('stats.csv',index_col=0);h=pd.read_csv('hold.csv');nav=pd.read_csv('nav.csv',header=[0,1],index_col=0,parse_dates=True)
def calc(mode):
 n=nav[mode];n=n/n.loc[:'1992'].iloc[-1];return n
x=calc('Delay')
r=x.groupby(x.index.year).last().pct_change().loc[1993:]
assert np.allclose(r,pd.read_csv('Delay.csv',index_col=0))
assert x.index.is_unique
assert np.allclose((1+r).prod(),x.iloc[-1])
w=h[(h['mode']=='Delay')&(h.year>=1993)].copy()
for i in [1,2,3,5,10]:
 assert np.allclose(w[w['rank']<=i].groupby('year').ret.mean().values[:-1],nav.Delay.groupby(nav.index.year).first().pct_change().loc[1994:,str(i)].values)
o=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>标普500年度动量复核</title><style>body{margin:auto;max-width:1130px;padding:4%;font:16px/1.65 system-ui;color:#142f43}h1,h2{line-height:1.25}h2{margin-top:38px;border-top:3px solid #188577;padding-top:15px}small,a{color:#007365}div{overflow:auto}table{width:100%;border-spacing:0;font:14px/1.65 system-ui;font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}td,th{padding:6px 9px}th{color:white;background:#15354a}td:first-child,th:first-child{position:sticky;left:0;background:#e2efef;color:#103746;text-align:left}tr:nth-child(even){background:#f1f6f8}b{color:#b0391d}strong{color:#006e62}summary{cursor:pointer;color:#007365;padding:6px} @media print{body{font-size:11pt}td,th{font-size:9pt;padding:3px}div{overflow:visible}tr{break-inside:avoid}}</style><small>MAS　/　独立历史复核　　1993.01 — 2026.12.28　　美元 · 税费前</small><h1>每年买入标普500上一年涨幅最高的股票</h1><p>按年末历史成分重排、含息、下一交易日收盘执行。前两名在本样本中复合增长最快，但从 2000 年 3 月至 2002 年 10 月，组合每 100 美元只剩约 9.8 美元。统计使用每日收盘净值。2026 年为部分年度。</p>''']
def pct(v):return ('<b>' if v<0 else '')+f'{v:.2%}'+('</b>' if v<0 else '')
def tab(cols,rows):
 o.append('<div><table><thead><tr>'+''.join('<th>'+str(v)+'</th>' for v in cols)+'</tr></thead><tbody>')
 for row in rows:o.append('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>')
 o.append('</tbody></table></div>')
def title(t):o.append('<h2>'+t+'</h2>')
def names(k):return '标普全收益' if k=='SPTR' else '前'+k+'名'
def stats(mode,end=2026):
 a=s[(s['mode']==mode)&(s.start==1993)&(s.end==end)]
 count=end-1992
 tab(['组合','1万美元终值','CAGR','正收益年','跑赢年','最大回撤','峰值','谷底'],[[names(k),f'${t.x*10000:,.0f}',pct(t.CAGR),f'{t.positive}/{count}',f'{t.beat}/{count}' if k!='SPTR' else '—',pct(t.MDD),t.peak,t.bottom] for k,t in a.iterrows()])
stats('Delay')
title('逐年收益率 · 按自然年切分')
o.append('<p>1 月首个交易日收盘换仓，因此该日的涨跌归给旧持仓。1993 年首日之前持有现金。每年重置等权，年中权重自然漂移。下表的年度收益与单只股票从买入至卖出的收益略有差异。</p>')
def years(df):tab(['年份']+list(map(names,df.columns)),[[str(y)+('*' if y==2026 else '')]+list(map(pct,t)) for y,t in df.iterrows()])
years(r)
title('第四张图 · 从指定持仓到独立选股')
tab(['方法','前1终值（万美元）','前2终值（万美元）','前1 CAGR','前2 CAGR'],[[label]+[f'{t.x:,.1f}' for t in v]+[pct(t.CAGR) for t in v] for mode,label in [('Chart','按图持仓，价格近似'),('Price','独立价格排名，补 Dynegy'),('Raw','独立价格排名，不补 Dynegy'),('TR','含息排名与持有，年末收盘'),('Delay','含息，次年首日收盘'),('Full','含息，要求两端价格，首日收盘')] for v in [list(s[(s['mode']==mode)&(s.start==1993)&(s.end==2026)].iloc[:2].itertuples())]])
o.append('''<p>图示约 1,700 万及 3,700 万美元。1993 年 Lotus 从 19.625 升到 55，涨 180.25%，略高于 DSC 的 179.55%。图中 1994 年买入 DSC 和 Clark，数据库选 Lotus 和 DSC。2000 年 Dynegy 仅有 2 月起的连续行情，主口径用独立年度榜单的 +361% 补排名，持有期仍用日线。Raw 保留短历史，Full 排除缺期初价者。Chart 只用于核对前两名。2012 年 El Paso 按最后报价退出约 +8.2%，图中约 +20%，涉及收购现金、换股及认股权证。2013 年 Sprint 按未作选择的每股现金 5.647658 美元加 0.261744048 股计算。</p>''')
title('截止 2025 年末 · 33 个完整自然年');stats('Delay',2025)
title('不同入场年份 · 连续十个完整自然年年化收益')
z=nav.Delay.groupby(nav.index.year).last().pct_change().loc[1990:2025]
roll=(1+z).rolling(10).apply(np.prod).dropna()**.1-1
print('rolling',roll.gt(roll.SPTR,axis=0).sum(),roll.min())
roll.index=[f'{i-9}–{i}' for i in roll.index];years(roll)
o.append('<p>27 个窗口高度重叠，不能视为独立试验。</p>')
title('逐年买入名单 · 按上一年含息涨幅降序')
o.append('<p>代码采用数据库标识，可能是后来的简称。后缀为历史证券标识。点击年份查看排名收益、换仓至换仓收益和最后报价日。报价提前结束时，剩余期间视为现金。NaT 表示未能成交。</p>')
for y,g in w.groupby('year'):
 o.append(f'<details><summary>{y}　'+'　'.join(g.ticker)+'</summary>')
 tab(['名次','标识','排名收益','持有收益','最后报价'],[[t.rank,t.ticker,pct(t.prior),pct(t.ret),t.last] for t in g.fillna('NaT').itertuples()]);o.append('</details>')
title('方法、数据及局限')
o.append('''<p>按上年最后交易日当时已生效的成分名单筛选。用上上年末至上年末的复权收益排名。期初缺失时使用当年首个可用收盘价，期末缺失排除。Full 要求两端都有价格。价格版按复权序列扣回数据库记录的现金分配估算，分拆及特别分配可能与原图不同。收益全部复投，无融资、税费、滑点及现金利息。年化按 34 期或 33 期。日回撤为每日收盘净值相对截至当日历史高点的跌幅，未计盘中波动。</p><p>主口径与 Full 用次年首日收盘，其他口径使用信号日收盘作理论复核。提前终止报价按最后可得价转现金，未逐笔重建合并对价，Sprint 另计。买入日无报价留现金。前50名仅作分散对照。基准为标普500全收益指数，无基金管理费。数据为第三方重建，存在代码沿革、退市及复权误差。结果为历史复核，未作样本外验证。</p><p><a href="https://github.com/Johnbrick123/sp500-data">历史成分与行情</a> · <a href="https://finance.yahoo.com/quote/%5ESP500TR/history/">标普全收益</a> · <a href="https://www.visualcapitalist.com/top-sp-500-stocks-by-annual-returns/">年度涨幅核对</a> · <a href="https://www.sec.gov/Archives/edgar/data/101830/000119312513300645/d571715ds8pos.htm">Sprint 文件</a> · <a href="https://github.com/raysyhuang/multi-agentic-screener/blob/main/docs/research_registry.md">MAS 研究登记</a></p></html>''')
open('SP500_1993_2026.html','w').write(''.join(o))
