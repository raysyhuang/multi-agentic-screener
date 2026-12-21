# NDX 历史财报记录

拉取日期为 2026-12-21（上海时间）。数据文件为 `earnings.csv`。

- 来源清单取自提交 `b304d5d7a4f3afa3f6ed98fe44a72ea7b7b893e9` 的 `research-exchange/queen/ndx100-fill-20261114-v1.1/raw/adj/`，以 265 个 CSV 文件名去掉扩展名作为查询代码。
- 通过 FMP Calendar 的 `earnings-company`（按 symbol 查询 Earnings Report，`/stable/earnings`）逐一查询。参数为 `symbol=<ticker>`、`includeReportTimes=true`、`limit=200`、`from_date=2006-01-01`、`to_date=2026-11-12`。单次返回均未触及 200 条上限。对未查到的代码取消日期参数复查。
- 按返回的 `date` 筛选 2006-01-01 至 2026-11-12，含首尾两日。225 个代码共 15,781 行，按 symbol、date 升序排列。保留同日多条记录和数值为空的记录。仅按原代码查询，未映射更名代码或核验代码复用。
- `time` 为 FMP 返回的盘前（bmo）或盘后（amc）。缺失时间共 1,057 行。所有缺失值留空，未推断或补值。

## FMP 两次均返回 not_found 的 40 个代码

AMLN、BMC、CA、CELG、CEPH、CTRP、CTRX、DTV、ERTS、ESRX、FLIR、FWLT、GENZ、HANS、IACI、JAVA、JOYG、KFT、KRFT、LEAP、LINTA、LMCA、MYL、NIHD、PCLN、PETM、PPDI、QQQQ、QVCA、RIMM、SHLD、SHPG、SIAL、SYMC、TLAB、VIAB、VMED、WCRX、WFMI、YHOO
