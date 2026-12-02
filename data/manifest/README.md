# The manifest

| File | What it is |
|---|---|
| `issues.csv` | one row per listing of the publisher's lists: the issue id, the PDF's SHA-256, size and page count, its status, and where it sits in the dataset. Built by `gz manifest build` from `../source/` and the PDFs |
| `corrections.csv` | six listings whose PDF is not the issue the list names, each with what its masthead says |
| `split.csv` | each PDF's `half` and `held_out` group |

## The split

Every PDF belongs to one half, `dev` or `test`, so that a whole issue is always on one side. The halves were assigned
once, by a salted hash of the PDF's SHA-256, before any rule or threshold of the pipeline was chosen, and never
changed. Rules are tuned on `dev`; every accuracy figure we report is measured on `test`.

Two groups are also marked `held_out`: the issues of the 1970s (`decade`) and the PDFs made by Aspose (`producer`).
No model was trained on them, so they show how the trained readers do on print and files they have never seen.

Counts: dev 5,441 PDFs (of which 545 held out by decade and 189 by producer), test 5,401 (546 and 189).
