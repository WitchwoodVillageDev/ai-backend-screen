# Extra questions (answer key)

A larger test set than `SAMPLE_QUESTIONS.md`: 20 questions the PDFs answer and
20 they don't. Score it with:

```
python evaluate.py --key EXTRA_QUESTIONS.md -k 3
```

Numbering continues from `SAMPLE_QUESTIONS.md` (which ends at 8). Pages are
1-indexed PDF pages.

Files:
- `defender` = `docs/defender-series-vinyl-windows-spec-sheet.pdf` (2 pages)
- `impervia` = `docs/impervia-spec-sheet-pros.pdf` (3 pages)

The **Evidence** column is what `evaluate.py` checks: each group is
`source: term, term`, groups are separated by ` ; `, and every term of a
group must appear (case-insensitive) in one retrieved chunk from that source.

## Answerable

| # | Question | Expected source | Page | Answer | Evidence |
|---|----------|-----------------|------|--------|----------|
| 9 | How much UV light does the laminated insulating glass in Defender Series windows block? | defender | 1 | Nearly 100% of UV rays | defender: nearly 100% of uv rays |
| 10 | Do Defender Series windows come with installation holes already drilled? | defender | 1 | Yes, pre-drilled into the frame | defender: pre-drilled |
| 11 | On which Defender Series window style is tempered glass in the bottom sash available? | defender | 1 | Single-hung only (footnote 3) | defender: tempered in bottom sash, single-hung windows only |
| 12 | How much more light do Defender InView screens let in than conventional screens? | defender | 2 | 14% more light (and 8% more open) | defender: 14% more light |
| 13 | What is the maximum height of a Defender Series sliding window? | defender | 2 | 72" (table row "Sliding") | defender: sliding, max. height: 72" |
| 14 | What are the FL approval numbers for the Defender Series single-hung window? | defender | 2 | 17235 and 17792 (table row) | defender: single-hung, 17235, 17792 |
| 15 | What is the minimum width of a Defender Series special shapes window? | defender | 2 | 8" (table row) | defender: special shapes, min. width: 8" |
| 16 | Which Defender Series windows come with automatically locking hardware as standard? | defender | 2 | Single-hung, double-hung and sliding | defender: automatically locking hardware comes standard, single-hung, double-hung and sliding |
| 17 | What dual-color frame option is available for the Defender Series? | defender | 2 | White interior with Bronze exterior | defender: white interior with bronze exterior |
| 18 | What obscure glass styles can be ordered for Defender Series windows? | defender | 2 | Frosted or Obscure, both with Neat Low-E | defender: frosted with neat low-e |
| 19 | What is the U-Factor range of the Impervia vent double-hung window? | impervia | 2 | 0.23-0.52 (table row) | impervia: vent double-hung, 0.23-0.52 |
| 20 | What is the design pressure of the Impervia fixed frame direct set window? | impervia | 2 | +50/-55 (table row) | impervia: fixed frame direct set, +50/-55 |
| 21 | What is the maximum width of an Impervia vent casement window with impact glass? | impervia | 3 | 35-1/2" (footnote 8) | impervia: vent casement with impact glass max width is 35-1/2" |
| 22 | What industry standard does the Impervia powder-coat finish meet? | impervia | 2 | AAMA 624 | impervia: aama 624 |
| 23 | How many samples were used in Impervia's tensile strength testing, and to what standard? | impervia | 3 | 5 samples, ASTM D638 (footnote 6) | impervia: 5 samples, astm d638 |
| 24 | What additional finishes are offered for the Impervia cam-action lock? | impervia | 2 | Satin Nickel, Bright Brass, Oil-Rubbed Bronze | impervia: cam-action, satin nickel, bright brass, oil-rubbed bronze |
| 25 | What is the Satin Nickel finish limited to on Impervia casement and awning hardware? | impervia | 3 | Only available for the fold-away crank (footnote 16) | impervia: only available for fold-away crank |
| 26 | At what height do Impervia two- and three-panel sliding patio doors require field assembly? | impervia | 2 | 95.5" or taller ships knock-down | impervia: 95.5" in height, field assembly |
| 27 | What colors are the Impervia blinds-between-the-glass available in? | impervia | 3 | White, Slate Gray, Espresso | impervia: blinds, white slate gray espresso |
| 28 | What does Impervia's STC sound control glass consist of? | impervia | 3 | Dissimilar glass thickness, 3mm/5mm or 5mm/3mm (footnote 13) | impervia: dissimilar glass thickness, 3mm/5mm |

## Not answerable (information isn't in the documents)

| Question | Why it isn't answerable |
|----------|-------------------------|
| What is the price of an Impervia casement window? | No prices anywhere |
| How many years does the Impervia warranty last? | Warranty is mentioned, but no term is given |
| What is the STC rating of Defender Series windows? | Noise reduction is claimed, but no STC number is given |
| Which retailers sell Defender Series windows? | No retailers listed |
| What is the lead time for ordering Impervia sliding patio doors? | No ordering or delivery information |
| How much does an Impervia sliding patio door panel weigh? | No weights |
| How should Impervia fiberglass frames be cleaned? | No care instructions |
| Does Pella offer installation services in Texas? | No service areas |
| What is the air infiltration rating of Defender Series windows? | Not among the performance values |
| What is the visible transmittance of SunDefense Low-E glass? | Glass is named, but no optical values |
| How many Impervia windows did Pella sell in 2024? | No sales figures |
| What is the R-value of the Impervia foam-insulated frame? | Foam option is named, but no R-value |
| Who is the CEO of Pella Corporation? | No company leadership information |
| Do Defender Series windows qualify for a federal tax credit? | ENERGY STAR is mentioned, tax credits aren't |
| What is the Miami-Dade NOA number for Impervia windows? | Only FL approval numbers are given |
| What water penetration test pressure were Defender Series windows tested to? | No water test values |
| How do Defender Series windows compare in price to Andersen 100 Series windows? | No prices, and no Andersen 100 Series comparison |
| What maximum wind speed in mph are Defender Series windows rated for? | Design pressures are given, not wind speeds |
| How much does it cost to ship Impervia windows to Florida? | No shipping information |
| What caulk does Pella recommend for installing Defender Series windows? | No installation materials named |
