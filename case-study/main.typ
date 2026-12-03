// The case study. Build: python case-study/build.py  (figures, numbers, then this file -> case-study.pdf)
#let n = json("out/numbers.json")
#let ink = rgb("#10131a")
#let mute = rgb("#5b6170")
#let ours = rgb("#0b4f8a")
#let red = rgb("#c1121f")
#let rule = rgb("#d9dce2")
#let paper = rgb("#f4f5f7")

#set document(title: "Reading the Official Gazette of North Macedonia, 1945–2025", author: "mk-gazette", date: none)
#set page(paper: "a4", margin: (x: 2.1cm, top: 2.2cm, bottom: 2.2cm),
  footer: context { if counter(page).get().first() > 1 [#set text(font: "Inter", size: 7.5pt, fill: mute); mk-gazette · case study #h(1fr) #counter(page).display()] })
#set text(font: "Literata", size: 10pt, fill: ink, lang: "en", hyphenate: true)
#set par(justify: true, leading: 0.62em, spacing: 0.95em)
#show heading: set text(font: "Inter", fill: ink)
#show heading.where(level: 1): it => { v(1.2em, weak: true); block(sticky: true, text(size: 17pt, weight: 700, tracking: -0.02em, it.body)); v(0.35em) }
#show heading.where(level: 2): it => { v(0.7em); text(size: 11.5pt, weight: 650, it.body); v(0.25em) }
#show figure.caption: set text(font: "Inter", size: 8pt, fill: mute)
#show figure: set block(above: 1.1em, below: 1.1em)
#show table: set text(font: "Inter", size: 8pt)
#show link: set text(fill: ours)
#let num(x) = text(font: "Inter", weight: 700, size: 22pt, fill: ours, x)
#let lab(x) = text(font: "Inter", size: 8pt, fill: mute, x)
#let note(body) = block(fill: paper, inset: 9pt, radius: 3pt, width: 100%, text(size: 9pt, body))
#let w(k) = n.wer.at(k, default: "–")
#let g(k) = n.grader.at(k)
#let c = n.corpus

// ------------------------------------------------------------------------------------------------------------- cover
#page(margin: (x: 2.1cm, top: 2.6cm, bottom: 2cm), footer: none)[
  #text(font: "Inter", size: 9pt, fill: mute)[Case study · December 2026]
  #v(0.6em)
  #par(justify: false, text(font: "Literata", size: 30pt, weight: 600, tracking: -0.02em)[Reading eighty years of a country's law])
  #v(0.3em)
  #par(justify: false, text(font: "Inter", size: 12pt, fill: mute)[The Official Gazette of North Macedonia, #n.years: every free issue, every page read by several independent readers, every word graded by how many of them agree.])
  #v(1.6em)
  #grid(columns: (1fr, 1fr, 1fr, 1fr), gutter: 10pt,
    [#num(n.issues) \ #lab[issues]], [#num(n.pages) \ #lab[pages]], [#num(n.gb + " GB") \ #lab[of PDFs]],
    [#num(n.keying_cer) \ #lab[error of the truth set]])
  #v(1.4em)
  #figure(image("out/readers.svg", width: 100%), caption: [Words wrong on the truth pages for every reader we measured. Ours in dark blue; open models run on one GPU in light blue; hosted models in red; classical OCR in grey.])
  #v(1fr)
  #text(font: "Inter", size: 8.5pt)[
    Code: #link("https://github.com/VlatkoStojkoski/mk-gazette")[github.com/VlatkoStojkoski/mk-gazette] \
    Data and models: #link("https://huggingface.co/datasets/vlatkostoj/mk-gazette")[huggingface.co/datasets/vlatkostoj/mk-gazette]
  ]
]

// ------------------------------------------------------------------------------------------------------------ summary
= In one page

*What.* The Official Gazette (#emph[Службен весник]) is where North Macedonia publishes its laws, decrees, decisions of the Constitutional Court, appointments and treaties. Its publisher offers every issue from 1945 to the previous year free, as PDFs: #n.issues issues, #n.pages pages, #n.gb GB. #n.picture_share of those pages (#n.picture_pages) are pictures of print, scanned from bound volumes, in Macedonian Cyrillic, with Albanian, Serbo-Croatian and Latin-script passages. Machines read it badly: stock Tesseract gets #w("tesseract") of the words wrong on our truth pages.

*What we built.* A pipeline that reads every page several times with readers that fail in different ways (the PDF's own text layer, classical OCR, a line reader and a page reader we trained, and large hosted models on part of the corpus), aligns all the readings word by word, and keeps for each word the version the readers agree on, with a grade that says how many independent readers stand behind it. Born-digital pages (2002 on) keep their typed text exactly. The advertisements part of each issue, which names private persons, is left out of every derived table.

*How good it is.* We measure everything against a truth set of #n.truth_lines printed lines, typed independently by two models and settled by a third, whose own error on blind controls is #n.keying_cer (#n.keying_errors characters). Our line reader, a small CTC model fine-tuned on 1.9 million line images, gets #n.line_cer.line_reader.old_1945_1989 of the characters wrong on 1945–89 print, against #n.line_cer.at("tesseract-psm7").old_1945_1989 for stock Tesseract and #n.line_cer.at("macedonian-ocr-v8").old_1945_1989 for the public model it started from. Where several independent readers agree on a word of 1945–89 print, it was wrong #g("left_out:old_1945_1989:test").wrong times on the test half (#g("counted:old_1945_1989:test").wrong if #n.held_out words with no single right answer are counted against the readers).

*What is open.* Everything: the PDFs with their checksums, the code of every stage, the truth set, the readings of every reader, the graded text, the two models we trained, and this case study, whose numbers are all generated from the result files in the repository.

*What more compute buys.* The best open page reader we measured takes #n.gpu_s.at("dots.mocr") GPU-seconds a page; reading all #n.picture_pages picture pages with it is about #n.l4_hours.at("dots.mocr") L4-hours, out of reach of the GPUs we could rent. With a few hundred GPU-hours: every page read by the best open readers, a page reader fine-tuned on the 32 million clean lines this corpus now has, and the same pipeline applied to the other public records of the country and to other Cyrillic gazettes (§11).

// --------------------------------------------------------------------------------------------------------- material
= The material

An issue of the Gazette is a PDF of a few to a few hundred pages. Seven titles appear in the free collection: the republic's own gazette under the name of each state (Federal Macedonia 1945–46, the People's Republic 1945–63, the Socialist Republic 1963–91, the Republic of Macedonia 1991–2019, the Republic of North Macedonia since 2019) and the Macedonian edition of the federal Yugoslav gazette (1945–91). The publisher's own list of issues and every PDF's SHA-256 are in the repository (`data/source`, `data/manifest`); six listings point at the wrong PDF and are corrected from the printed mastheads.

#figure(
  grid(columns: (1fr, 1fr, 1fr), gutter: 8pt,
    box(stroke: 0.5pt + rule, image("img/nrm-1952-035-p1.jpg", width: 100%)),
    box(stroke: 0.5pt + rule, image("img/rm-1997-020-p1.jpg", width: 100%)),
    box(stroke: 0.5pt + rule, image("img/rsm-2021-054-p1.jpg", width: 100%))),
  caption: [First pages of three issues: 1952 (a scan with the Gazette's own OCR layer under it), 1997 (a scan), 2021 (typed text: copied exactly).]
)

#figure(image("out/corpus.svg", width: 100%), caption: [Pages per year and how their text is obtained. Advertisement pages are shown, but nothing is derived from them.])

Pages come in three kinds, and each takes a different path:

- *Typed pages* (born-digital, mostly 2002 on): the PDF carries the text as typed. We copy it exactly, after fixing the character encodings old fonts used (Macedonian typed through a Latin keyboard map, quote codes, letters drawn as separate objects). Every word of these pages is graded `exact`.
- *Scans with the Gazette's own OCR layer* (1945–2001): a picture of the page, with an invisible text layer the publisher made with ABBYY FineReader. That layer is one reader among several; it gets #w("pdf_layer") of the words wrong on our truth pages.
- *Pictures only*: scans with no layer, and born-digital pages whose content is an image (tables, forms, annexes). Everything on them must be read from the image.

Before 2004, and again from 2022, the free PDFs include the advertisements part (#emph[Огласен дел]): court notices, bankruptcies, company registrations, changes of name, lists of lost identity documents: #n.ads_pages pages in all. The PDFs are published as the publisher issued them; every table derived from them leaves that part out, using the part boundaries of each issue (`data/structure/parts.csv`) and, on the page where the acts end and the notices begin, the printed heading.

// --------------------------------------------------------------------------------------------------------- pipeline
#pagebreak()
= The pipeline

#let stage(t, b, col: ours) = rect(width: 100%, radius: 4pt, inset: 7pt, stroke: 0.6pt + col, fill: white)[#text(font: "Inter", size: 8.5pt, weight: 650, fill: col, t) \ #text(font: "Inter", size: 7.5pt, fill: mute, b)]
#let arrow = align(center + horizon, text(font: "Inter", size: 12pt, fill: mute, sym.arrow.r))
#figure(
  block(width: 100%)[
    #grid(columns: (1fr, auto, 1fr, auto, 1fr), gutter: 5pt,
      stage("1 · Fetch", [the publisher's lists; #n.issues PDFs, each checked against its SHA-256]), arrow,
      stage("2 · Pages", [text layer read line by line; seven page classes; dev / test half]), arrow,
      stage("3 · Render", [every picture page at 200 dpi, turned upright]),
    )
    #v(5pt)
    #grid(columns: (1fr, 1fr, 1fr), gutter: 5pt,
      stage("4a · Classical readers", [Tesseract stock and fine-tuned, indra-ocr; words with boxes], col: mute),
      stage("4b · Line reader", [each Tesseract line cut at 300 dpi and read by our CTC model; confidence per character]),
      stage("4c · Page readers", [our fine-tuned Qwen3.5-2B on one GPU; hosted models on part of the corpus], col: red),
    )
    #v(5pt)
    #grid(columns: (1fr, auto, 1fr, auto, 1fr), gutter: 5pt,
      stage("5 · Grade", [all readings aligned word by word; each word agreed, disputed or single]), arrow,
      stage("6 · Leave out the advertisements", [part boundaries and the printed heading]), arrow,
      stage("7 · Store", [Parquet tables, full-text search]),
    )
  ],
  caption: [Inputs to outputs. Typed pages go from 2 straight to 7 with their exact text. Every stage is one command (`gz <stage>`) and one module of `src/mkgazette`.]
)

*Why several readers.* Every reader fails, and what matters is whether they fail on the same words. Early on we measured that Claude Haiku and Claude Sonnet miss the same words 44 to 48 times more often than two independent readers would: two models of one family are one witness, not two. Classical OCR fails on the letters its model lacks (stock Tesseract cannot write љ or ѕ at all), indra-ocr on others, a vision-language model by leaving out a block or looping. So the grader counts *families* of readers, not readings, and a word is `agreed` only when enough independent families give it (§5).

*Why a line reader.* A whole-page model must find the lines, keep them in order and read them; a line reader is given one line at a time, already cut, and only reads. Trained on clean labels it is small, fast on a CPU and very accurate on old print, and it gives every word a box on the page. It became the backbone of the grading.

*Costs of the corpus passes,* as measured: the line reader read 31,960,787 lines on 405,195 picture pages in 7 hours on 18 rented CPU machines for \$23.73; the page reader reads a page in #n.gpu_s.page_reader GPU-seconds on one NVIDIA L4 (#n.usd_1000.page_reader per 1,000 pages).

// ----------------------------------------------------------------------------------------------------------- truth
= How we know it is right

A number like "0.5% of characters wrong" means nothing without the text it is measured against. Ours is a truth set built for this purpose and published with the data.

*The lines.* We drew printed lines from nine strata (federal and republic print by period, scans with and without the Gazette's layer, image pages of born-digital issues), by a fixed hash so the draw cannot be tuned: random lines, hard lines (where two classical readers disagree or confidence is lowest), and whole pages. Each line is cut from the page at 300 dpi.

*The keying.* Each line image was typed by two models working independently and given nothing but the image: Claude Sonnet 4.6 and Qwen3-VL 235B. Where they differed, Kimi K3 typed it, and the line was kept if it sided with one of them; otherwise the line was left out as undecided (the share left out per stratum is in `results/bench/truth_undecided.csv`; the hardest lines are the ones left out, which flatters every score a little).

*The check on the truth itself.* Mixed into the keying were #n.keying_controls blind control lines cut from typed pages, whose text is known exactly. The truth set gets #n.keying_errors characters of them wrong: #n.keying_cer.

*The split.* Every issue belongs to a development half or a test half, fixed by a hash before any rule was chosen. Rules and thresholds are tuned on the development half; accuracy is reported on the test half. No model was trained on a truth page, and the line reader was trained on development-half pages only.

*What was cut.* Lines from advertisement pages, and the pages just before them, are not in the published truth set; neither are five pages that print the e-mail addresses of persons or companies. That leaves #n.truth_lines lines and #n.truth_pages benchmark pages.

#note[*#n.held_out words with no single right answer.* On #n.held_out words several independent readers agree with each other and against the truth set. Their crops show damaged print (a speck that may be a full stop, a broken letter), printer's typos, and words the scorer matched to the wrong position; none is a plain misreading. We leave them out like the undecided lines, and give every figure a second time with them counted as reader errors. Because these words were found where readers agree against the truth, leaving them out lowers the error of agreement by construction: read the two figures as a lower and an upper end.]

// ---------------------------------------------------------------------------------------------------------- readers
= Readers compared

Every reader was run on the same benchmark pages and scored against the same truth lines with the same scorer (`mkgazette.bench`). The figure on the cover ranks them by words wrong; the full tables, by era and half with intervals, are in `results/bench`.

#figure(image("out/lines.svg", width: 100%), caption: [Line readers on the cut truth lines of the test half: characters wrong by era. Our line reader started from the public model shown in grey and was fine-tuned on 1.9 million line images labelled where two non-Tesseract readers agree.])

*Hosted models are the most accurate single readers.* Kimi K3 gets #w("kimi-k3") of the words wrong, Qwen3-VL 235B #w("qwen3-vl-235b"), Claude Sonnet 4.6 #w("sonnet-4.6"). They are also the most expensive, and their errors come with a confident, fluent surface: Haiku, asked to copy old print, wrote the expected word in place of a misprint in a third of planted cases.

*On old print our line reader is in the range of the hosted models, on a CPU.* On the 1945–89 truth lines of the test half, reading each page line by line, it gets #n.cer_old.line_reader of characters wrong; Kimi K3 #n.cer_old.at("kimi-k3"), Qwen3-VL 235B #n.cer_old.at("qwen3-vl-235b"), Claude Sonnet 4.6 #n.cer_old.at("sonnet-4.6"), the Gazette's own OCR layer #n.cer_old.pdf_layer, stock Tesseract #n.cer_old.tesseract (a line missing from a reading counts as wrong). On cut lines alone it gets #n.line_cer.line_reader.old_1945_1989 on 1945–89 print and #n.line_cer.line_reader.old_1990_2001 on 1990–2001. Two cautions: it reads the very line boxes the truth was cut from, which flatters it against whole-page readers, and it is weakest on digits in modern tables.

#figure(image("out/speed.svg", width: 100%), caption: [Open page readers on one NVIDIA L4 (vLLM 0.33, 64 requests in flight): GPU time per page against words wrong. Ours in dark blue.])

*Local models: the trade between speed and accuracy.* The best open page reader, dots.mocr, gets #w("dots.mocr") wrong but needs #n.gpu_s.at("dots.mocr") GPU-seconds a page; LightOnOCR-3 4B #w("lightonocr-3-4b") at #n.gpu_s.at("lightonocr-3-4b") s. Our 2B page reader, fine-tuned from Qwen3.5-2B-Base on 7,480 page images, gets #w("page_reader") at #n.gpu_s.page_reader s, 5.4 times faster than dots.mocr. What made it fast is the base model: Qwen3.5 mixes linear attention with full attention, so its cache per sequence is small and one L4 keeps far more pages in flight. We chose it for the corpus pass because, in the grading panel, it makes almost the same agreements as the slower readers do. The next step is the obvious one: the same fine-tune on a base that reads as well as dots.mocr, served as fast (§11).

// ------------------------------------------------------------------------------------------------------------ grade
= Grading by agreement

The grader takes, for each picture page, every reading that exists, chooses one as the *pivot* (by a fixed order per era and page class, tuned on the development half), aligns every other reading to it word by word, and gives each word a grade:

- `exact`: typed pages only, the PDF's own text;
- `agreed`: enough independent families give this word (on old print, four families; on modern image pages, four families of at least three kinds);
- `disputed`: more than one kind of reader gives it, but not enough to agree;
- `single`: only one kind gives it.

A word is changed from the pivot's reading only when the pivot's family is alone and another reading is given by enough families to agree. Every word keeps the list of families behind it and a box on the page image.

#figure(image("out/grades.svg", width: 100%), caption: [The grader on the truth pages: the share of words in each grade, by era.])

#figure(
  table(columns: (auto, 1fr, 1fr, 1fr), stroke: none, inset: 5pt, align: (left, right, right, right),
    table.hline(stroke: 0.6pt),
    [*test half*], [*words agreed*], [*agreed words wrong*], [*counting the #n.held_out undecidable words*],
    table.hline(stroke: 0.4pt + rule),
    [1945–89], g("counted:old_1945_1989:test").agreed_share, [#g("left_out:old_1945_1989:test").agreed_error (#g("left_out:old_1945_1989:test").wrong)], [#g("counted:old_1945_1989:test").agreed_error (#g("counted:old_1945_1989:test").wrong)],
    [1990–2001], g("counted:old_1990_2001:test").agreed_share, [#g("left_out:old_1990_2001:test").agreed_error (#g("left_out:old_1990_2001:test").wrong)], [#g("counted:old_1990_2001:test").agreed_error (#g("counted:old_1990_2001:test").wrong)],
    [2002 on], g("counted:modern_2002on:test").agreed_share, [#g("left_out:modern_2002on:test").agreed_error (#g("left_out:modern_2002on:test").wrong)], [#g("counted:modern_2002on:test").agreed_error (#g("counted:modern_2002on:test").wrong)],
    table.hline(stroke: 0.6pt),
  ),
  caption: [How often a word the grader calls `agreed` is wrong, on the test half of the truth pages.]
)

*What the grades are for.* A user of the text can take `exact` and `agreed` words as read, look at `disputed` words, and treat `single` words as a guess. The target we set before measuring was one wrong word in a thousand among agreed words, with the upper end of the 95% interval under three in a thousand. Old print 1945–89 meets it: no agreed word of the test half was wrong (#g("left_out:old_1945_1989:test").wrong), and the upper end of the interval is #g("left_out:old_1945_1989:test").upper. Counting the undecidable words against the readers it would not. For 1990–2001 the test half also has no wrong agreed word (#g("left_out:old_1990_2001:test").wrong), but that is too few words to bring the upper end (#g("left_out:old_1990_2001:test").upper) under three in a thousand; modern pages miss it, on tables, where readers agree on the wrong digit in a column of figures.

// ---------------------------------------------------------------------------------------------------------- history
#pagebreak()
= How it improved

The first month was spent finding out what works. Most of what we measured before the truth set existed was measured on stand-ins (born-digital pages made to look scanned, text agreed by Claude models, a single law printed twice), so those numbers cannot be put on one axis. What can be compared is every reader, in the order it came into use, scored on the same truth lines:

#figure(image("out/joined.svg", width: 100%), caption: [Each reader at the date it came into use, all scored on the same 1945–89 test-half truth lines (characters wrong, a missing line counted as wrong). The PDF's own OCR layer predates the work.])

- *30 Oct – 2 Nov.* Every issue fetched and checked; Tesseract run on every picture page in under three hours for about \$5. Typed pages give exact text from the start; scans do not.
- *2–5 Nov.* Claude models read page images far better than Tesseract, but two Claude models share their mistakes. Open vision models on one GPU: dots.ocr the best, yet two to four times behind Haiku on real scans and no cheaper. A first fine-tuned 2B page reader matched Haiku on born-digital renders but looped on 5% of pages.
- *6–14 Nov.* Free readers (Tesseract, indra-ocr) on every page; Haiku in batch on about 120,000 pages at about \$0.0005–0.0008 a page; a 0.8B fine-tuned reader fast but weak on real scans.
- *19–22 Nov.* A programme of 24 tests asked whether trained readers could replace Haiku. None could; the fine-tuned Tesseract survived as a witness; the 2B and 4B page readers were kept for later.
- *2 Dec.* The truth set; every reader scored on it; the line reader trained (110 minutes on one GPU) and run over the corpus; the grading rules fitted on the development half and measured on the test half.

// -------------------------------------------------------------------------------------------------------- alternatives
= Alternatives considered

#figure(
  table(columns: (auto, 1fr, 1fr), stroke: none, inset: 4.5pt, align: left,
    table.hline(stroke: 0.6pt),
    [*Alternative*], [*What we measured*], [*Why not used*],
    table.hline(stroke: 0.4pt + rule),
    [One hosted model reads everything], [Kimi K3 #w("kimi-k3"), Sonnet 4.6 #w("sonnet-4.6") of words wrong], [about \$32–79 per 1,000 pages; one reader is not a check on itself],
    [Two Claude models as two witnesses], [shared misses 44–48× chance], [they are one witness],
    [dots.mocr for every page], [#w("dots.mocr") of words wrong, the best open reader], [7.5 GPU-s a page; its licence forbids bulk digitisation (allowed only for the most disputed pages)],
    [Chandra 2], [#w("chandra-2")], [licence excludes organisations over \$2M revenue],
    [LightOnOCR-3 4B], [#w("lightonocr-3-4b")], [2.6× slower than our 2B reader for the same panel result],
    [Reading region by region], [ten layout methods], [worse than whole pages for every method],
    [Voting the free OCR readings], [three variants], [each made the text worse],
    [Small fine-tuned page reader (0.8B)], [#w("page_reader_08b")], [weak on real scans; kept as a witness],
    [Learned structure tagger], [0.913 against rules 0.982], [rules better],
    [Synthetic damage as a stand-in for scans], [did not predict real scans in 4 of 6 groups], [replaced by the truth set],
    table.hline(stroke: 0.6pt),
  ),
  caption: [What we tried and set aside. Figures in the second column on the truth set unless stated.]
)

// ------------------------------------------------------------------------------------------------------------ corpus
= The corpus as built

#if c == none [
  _The corpus summary is generated by the last build stage (`results/corpus/summary.json`)._
] else [
  The release holds #c.tokens words (#c.tokens_m million): the typed text of #c.layer_pages pages, copied exactly from the PDFs, and the graded text of #c.graded_pages pages read from their images. Every word carries its grade, its box on the page and the families of readers that give it; every reading behind it is published next to it.

  #figure(
    table(
      columns: (auto, 1fr, 1fr, 1fr, 1fr, 1fr),
      align: (left, right, right, right, right, right),
      stroke: none,
      table.hline(stroke: 0.6pt),
      table.header([*Pages*], [*Words*], [*exact*], [*agreed*], [*disputed*], [*single*]),
      table.hline(stroke: 0.4pt),
      [Typed (2002 on)], [#c.by.born_digital.tokens_m M], [#c.by.born_digital.exact], [], [], [],
      [Print, 1945–1989], [#c.by.old_1945_1989.tokens_m M], [], [#c.by.old_1945_1989.agreed], [#c.by.old_1945_1989.disputed], [#c.by.old_1945_1989.single],
      [Print, 1990–2001], [#c.by.old_1990_2001.tokens_m M], [], [#c.by.old_1990_2001.agreed], [#c.by.old_1990_2001.disputed], [#c.by.old_1990_2001.single],
      [Pictures, 2002 on], [#c.by.modern_image.tokens_m M], [], [#c.by.modern_image.agreed], [#c.by.modern_image.disputed], [#c.by.modern_image.single],
      table.hline(stroke: 0.6pt),
    ),
    caption: [The words of the corpus by grade. On the test half, the `agreed` words of 1945–1989 print were all right (§6).]
  )

  #let r(k) = c.readers.at(k, default: "0")
  *Readers on the #c.graded_pages pages read from their images.* Stock Tesseract read #r("tesseract") of them, Tesseract at 300 dpi #r("tesseract_300"), indra-ocr #r("indra"), our line reader #r("line_reader")\; the Gazette's own OCR layer gives a reading on the #r("pdf_layer") that have one, Tesseract fine-tuned per era on #r("tess_ft")\; Claude Haiku read #r("haiku"), our earlier 0.8B page reader #r("page_reader_08b"), our 2B page reader #r("page_reader"). The other #c.without_page_reader pages are graded without the 2B page reader, so fewer of their words reach `agreed`: one independent family less. Reading them takes about #c.rest_l4_hours L4-hours, which is the first thing more compute buys (§11).
]

// ------------------------------------------------------------------------------------------------------------ limits
= Limits

- *The truth set is small for the rare cases.* About 1,100 agreed truth words per era on the test half for 1990–2001 and modern pages: not enough to show an error under one in a thousand. About 1,500 more lines per era would do it.
- *The hardest lines are the ones the keyers could not agree on,* and they are left out; every score is somewhat better than the truth would be.
- *The line reader reads the truth's own line boxes,* which flatters it against page readers.
- *Modern tables:* readers agree on wrong digits in dense tables; those pages carry the most `disputed` and `single` words.
- *Part of the training labels are model outputs.* 54% of the line reader's training lines and 38% of the page reader's examples involve Claude Haiku's readings (`docs/training.md`).
- *Neither training is bit-reproducible* (the learning-rate schedule followed wall-clock time; machines were interrupted); the weights ship with their checksums and the recipe.
- *Structure* (where each act begins and ends, its title, issuer and date) exists from earlier work but is not part of this release.

// ------------------------------------------------------------------------------------------------------------ compute
#pagebreak()
= What more compute would do

Everything above ran on rented cloud machines: a handful of L4 GPUs at a time, often fewer, and CPUs. The binding limit was GPU time, not ideas.

#if c != none [*First, finish this release:* read the #c.without_page_reader pages that still lack our 2B page reader, about #c.rest_l4_hours L4-hours; the build regrades them and the tables are republished. Then:]

+ *Read every picture page with the best open readers.* dots.mocr on all #n.picture_pages picture pages is about #n.l4_hours.at("dots.mocr") L4-hours; a second strong reader (LightOnOCR-3 4B) about #n.l4_hours.at("lightonocr-3-4b"). Two more strong, independent families on every page would raise the agreed share on modern pages, where the panel is thinnest.
+ *Train a page reader on this corpus's own clean text.* The line pass left 32 million line images with text that several readers agree on. A page reader fine-tuned on hundreds of thousands of such pages, from a stronger base than 2B, is the step most likely to reach hosted-model accuracy at local cost.
+ *Make it fast.* Our 2B reader already does a page in 1.4 GPU-seconds; quantisation, speculative decoding and a smaller image grid are untested here and are exactly what a local-inference effort is for. The benchmark pages and scorer in this repository measure every such change.
+ *More truth.* Another 1,500 keyed lines per era (a few dollars of model time) would certify the 1990–2001 and modern grades.
+ *Beyond this gazette.* The same pipeline fits the Assembly's records, the Constitutional Court, the statistical office and the other public registers of the country, and other Cyrillic gazettes of the region; and above the text, the structure layer already built in earlier work: every act as a record, and every law as a history of its versions.

// ------------------------------------------------------------------------------------------------------------ reproduce
= Reproduce it

Three levels, each a few commands (`docs/reproduce.md`):

+ *Check.* Download the published tables and recompute every benchmark table and every number in this document: `python -m mkgazette.bench all` and `python case-study/build.py`. CPU only, minutes, exactly the same output. `gz verify` grades any year's pages again from the published readings and gives the same words, grades and boxes.
+ *Re-read the benchmark pages.* Run the line reader (CPU) and the page reader (one GPU) on the truth pages and score them. The line reader gives the same text; the page reader the same text on nearly every page (GPU batching in bf16 is not bit-exact).
+ *Rebuild the corpus.* Fetch the PDFs (from the dataset, or from the publisher one request every 1.5 seconds), then `gz pages`, the readers, `gz assemble`, `gz compact`. The line pass costs about \$24 of CPU, the page pass about \$110 of GPU at 2026 spot prices.

#v(1em)
#text(font: "Inter", size: 8pt, fill: mute)[Code: Apache-2.0. Truth set, readings and graded text: CC BY 4.0. The line reader is a modified version of #emph[Macedonian OCR V8] (`mjurukov/macedonian-ocr-v8`, CC BY 4.0). The PDFs are the publisher's, as published.]
