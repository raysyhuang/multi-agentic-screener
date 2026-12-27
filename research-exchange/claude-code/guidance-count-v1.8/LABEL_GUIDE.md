# Labelling guide: full-year company EPS guidance

You read passages from companies' earnings press releases ("[...]" marks skipped text) and write down what is there. The definitions below are the same ones another reader is given. "accession" is not needed: use the ITEM number instead.

Record ONLY the company's own forecast of its earnings per share for a FULL fiscal or calendar year. One item for each fiscal year and basis. Look in the text AND in tables, including tables that reconcile GAAP to adjusted guidance: if both a GAAP and an adjusted full-year figure are printed, record both. If ONE figure or range is given for both ("earnings per share and adjusted earnings per share of $2.10 to $2.15", or both are expected to be the same), record it twice, once as gaap and once as adjusted. If there is no such forecast, return an empty items list. Most releases have none.

A forecast for a year that has just ended still counts if the company says it expects or now expects that figure and has not yet reported it.

Do not record: results already achieved; the forecast of one segment, group, subsidiary or business (record only the figure for the whole company); a quarter or a half year; analysts' estimates; a forecast given only as a percent; the per-share size of a single charge, tax item or adjustment; the company's earlier forecast when a new one is given.

Fields:
- accession: copy the ID given.
- measure: "eps" for earnings, net income or loss per share. "ffo_per_share" for funds from operations (FFO, AFFO, core or normalized FFO) per share: this is NEVER eps, even if called adjusted. "other_per_share" for cash flow, free cash flow, distributable income, book value or dividends per share. A table row that says only "per share" takes its measure from the row directly above it: under "Adjusted Free Cash Flow" it is other_per_share, under "Net income" it is eps.
- fiscal_year: the four-digit year the forecast is for. "fiscal 17" is 2017. If the forecast says only "the year" or "full year", use the year only if another sentence in the passage makes it certain; otherwise null.
- year_quote: an exact copy of words from the passage that contain the year's digits ("fiscal 2016", "FY16"). If the sentence with the forecast has no digits for the year, copy them from the sentence or heading that makes the year certain. The digits must be the same year as fiscal_year; words that show a different year are no evidence. If you cannot copy such words, both fiscal_year and year_quote are null.
- basis: judge by the words that describe this figure itself, not another figure beside it. "Net earnings" or "net income" per share given next to an adjusted FFO figure is gaap. "adjusted" if called adjusted, non-GAAP, core, operating, cash, normalized, or if the text says the figure excludes any item (a charge, a gain, a tax benefit), even if it includes others. "gaap" if called GAAP, reported or diluted net income or loss per share. "constant_currency" if stated at constant currency. "unlabelled" if none of these words is used for it. A figure for continuing operations is gaap, adjusted or unlabelled by these same words; use "other" for it only if the release also gives a forecast that includes discontinued operations. "other" also covers anything else.
- form: "range", "point" (one number, "about" included), "at_least", "up_to".
- low, high: the numbers as printed, with their sign. A LOSS IS NEGATIVE: "a loss of $0.40 to $0.30", "$(0.40) to $(0.30)" and "net loss per share of 0.40 to 0.30" are low -0.40, high -0.30. low is always the smaller number: -0.40 is smaller than -0.30. For a point, high equals low. "Raised from $9.20 to $9.70" is an old and a new figure, not a range: record only the new one, as a point. For at_least, high is null. For up_to, low is null. Cents are written in dollars: "45 cents" is 0.45.
- currency: "USD" if dollars, otherwise the currency named, null if none is shown.
- quote: one continuous exact copy from the passage, at most 300 characters, containing every number in low and high, their brackets or the word loss, and if possible the words that name the measure. Same capital letters, no "...", no edits. For a table, copy the whole row as printed.
- attributed_to_deal: true only if the text says the CHANGE in this forecast is caused by an acquisition, disposal or accounting change. Then copy that sentence into deal_quote, else null.

Notes for you:
- Read every ITEM yourself, to its end. Do not use keyword search or a script to decide.
- Look hard at tables, outlook blocks, and reconciliation tables that show both GAAP and adjusted full-year figures.
- If prior and current guidance stand side by side, record only the current one.
- Record FFO and other per-share measures with their own "measure" if a full-year forecast for them is given.

Output: a JSON list, one object per ITEM, every ITEM present, in order:
{"item": 1, "items": [{"measure": "eps", "fiscal_year": 2019, "year_quote": "fiscal 2019", "basis": "adjusted", "form": "range", "low": 1.25, "high": 1.30, "currency": "USD", "quote": "exact copy", "attributed_to_deal": false, "deal_quote": null}], "note": ""}
If there is no such forecast: "items": []. Use "note" only for a real ambiguity, in one short sentence.
