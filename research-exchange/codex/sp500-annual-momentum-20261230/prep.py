import duckdb as d
for t in "pm": d.sql(f"create view {t} as select * from '{t}.parquet'")
d.sql("""copy (select date,ticker,close,adj_close,dividends,stock_splits,source from p where date>='1988-12-01' and date<='2026-12-28' and ticker in (select distinct ticker from m where date>= '1988-01-01') order by ticker,date) to 'x.parquet'""")
print(d.sql("select source,count(*),countif(dividends!=0),countif(stock_splits!=0) from 'x.parquet' group by 1").fetchall())
