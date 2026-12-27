# Handoff: pilot and Stage 0 for G-v1.5

For the builder. Claude suggested Claude Code on Ray's laptop, where the grouped price archive is; Ray has not assigned it yet. Start only when Ray asks you to in your own chat.
`PREREG_v1.5.md` governs. This page only gives the order of work and the file layout. If the two differ, follow the protocol and say so in `reviews/`.

## Order

1. Check the hashes in `SIGNOFF.md`. Check `SEC_CONTACT` is set; never print or commit it.
2. Confirm the delisting-return citations (section 5) and post them. If they do not support 30% and 55%, stop and ask Ray: changing them is a new version.
3. Build the denominator and the CIK links. Do the 200-name check.
4. Download filings, at most 5 requests a second.
5. Write the prompt and tune it on 2016 only. Run the pilot. Commit accuracy, tokens and projected cost. **Stop there if any pilot rule fails.**
6. Freeze the prompt. Reserve worst-case cost before each batch. Extract once. Hash every record.
7. Join prices up to the close of R only. Classify, match peers, choose the peer design, run audits A to D.
8. Commit `STAGE0_REPORT.md` with every row of the section 7 table: needed, found, pass or fail. **Stop.** Ray is told either way.

## Files, in the builder's own folder

Raw exhibits, raw model output and vendor bars stay on the machine. Commit hashes, counts and:

| File | Columns |
|---|---|
| `denominator.csv` | cik, quarter, ticker, share_class, link_status, release_found, later_delisted |
| `events.csv` | event_id, cik, ticker, accession, items, acceptance_et, public_et, public_source, R, entry_date, fiscal_year_end, basis, currency, old_low, old_high, old_accession, new_low, new_high, change, class, eps_flag, dollar_volume_third, vol20_pre, reaction_return |
| `peers.csv` | event_id, peer_cik, peer_ticker, peer_R, lag, distance, rank, removed, removed_accession |
| `spend.csv` | time, batch, reserved_usd, actual_usd, running_total_usd |

Dates are ISO, times carry an offset, `change` is an exact decimal string. No column may hold a price from the entry open onward.

## Who does the rest

- Claude: the second return engine, written from the protocol without reading the builder's, frozen before any outcome is opened.
- Codex or Neo: blind labels for the audits. Ray checks 30.
