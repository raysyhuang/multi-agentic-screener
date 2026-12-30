set -eu
# pip install pandas numpy pyarrow duckdb
for x in prices members; do
 curl -fLsS --retry 2 "https://github.com/Johnbrick123/sp500-data/releases/download/data/$x.parquet" -o "$(echo "$x"|cut -c1).parquet"
done
curl -fsSL -A 'Mozilla/5.0' 'https://query2.finance.yahoo.com/v8/finance/chart/%5ESP500TR?period1=597974400&period2=1798588800&interval=1d' -o tr.json
sha256sum -c inputs.sha256 || echo "Source revision changed. Check before comparing."
python prep.py
python run.py
python study.py
python report.py
