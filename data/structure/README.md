# Parts of each issue

`parts.csv`: every issue's pages as consecutive parts, `issue, part, first_page, last_page`. The parts tile each issue
exactly (16,085 rows for 10,842 issues).

| Part | What it holds |
|---|---|
| `main` | the acts |
| `ads` | the advertisements part (Огласен дел): notices that name private persons. Left out of every derived table |
| `contents_closing` | the closing table of contents |
| `colophon` | the publisher's imprint |
| `treaty`, `treaty_supplement` | international treaties printed in an issue |
| `eu_declaration` | EU declarations and common positions the state aligned with |
| `continuation` | the second or later part of an issue printed in several |
| `annex_roman` | annexes numbered in Roman numerals |

The boundaries come from an earlier structural pass over every issue (front matter, headings, item numbers) that is not
part of this repository; see `src/mkgazette/ads.py` for how they are used.
