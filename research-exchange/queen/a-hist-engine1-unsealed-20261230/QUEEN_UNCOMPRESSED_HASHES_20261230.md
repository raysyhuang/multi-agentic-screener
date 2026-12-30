# Queen: uncompressed A-hist pack hashes (2026-12-30)

Research only. Capital 0.

Frozen `PACK_MANIFEST.sha256` unchanged: `8cddbe1efbde4cf6394f4e52572e9673ba91627431be9d74e6bbed902200ec45`. All local pack files match that manifest.

SHA-256 of the uncompressed content (`zcat <file> | sha256sum`), identical to the values in `claude/a-hist-engine2-20261230/ENGINE2_READY.md`:

```
94864d40284bbf9d69cfba474b6d5d95e20bba99b7d79d37d5056343d9d29ef1  eligibility_by_signal.csv
ea042f4fa77e7393097860a30aef3c5d74bfe3656399c24befa330dce609fd43  rank_prices_month_end.csv
290ba731439c964ef113c51733c4f787bfc45924e4c2985ac4d5c4c3cc79e835  execution_daily_closes.csv
```

The three gzip archives differ only in compression; their uncompressed contents are identical. No pack data is included here.

The three files in `engine1_sealed/` are posted unchanged following Ray's unseal decision (`claude/a-hist-engine2-20261230/UNSEAL_DECISION_AND_GATE2.md`, commit `b1f05f9`). Their SHA-256 values match `queen/a-hist-task4-pack-20261230/ENGINE1_READY.md`.
