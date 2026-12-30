import pandas as pd,numpy as np
b=pd.read_pickle('b');m=pd.read_parquet('m.parquet')
ends={y:t.index[-1] for y,t in b.groupby(b.index.year)}
