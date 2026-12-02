# Settings of the earlier 300-dpi pass

`tesseract_300_settings.jsonl.gz`: one row per page the earlier 300-dpi CPU pass read (408,096 pages), with the two
things that pass did not decide by rule: `render` (whether the page image came from MuPDF at 300 dpi or was kept from an
older pdftoppm reading) and `lang` (`mkd` or `mkd+sqi`: one machine read every page with Albanian added). They were
read back from the stored output, so `witness.pass_300` can reproduce each page exactly.
