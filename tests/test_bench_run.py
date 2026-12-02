"""every benchmark end to end on a tiny synthetic truth set and benchmark folder"""
import gzip
import json

from mkgazette import grade as G
from mkgazette.bench import grade_score, keying, line_score, page_score, panel_score, write_jsonl

PAGE = ["Член 5", "Овој закон влегува во сила на 12 мај 1990.", "Се укинува Законот 3/1980."]


def truth_rows():
    rows = []
    for k, t in enumerate(PAGE):
        rows.append({"id": f"g{k}", "issue": "srm-1990-012", "pid": "aaaaaaaaaaaa-0003", "set": "page", "stratum": "abbyy_rep_1970_89",
                     "half": "dev", "gold": t, "decided_by": "keyers 1 and 2 agree", "unreadable": False, "no_text": False,
                     "keyers": {"k1": t, "k2": t}})
    rows.append({"id": "g9", "issue": "rm-2010-001", "pid": "bbbbbbbbbbbb-0002", "set": "random", "stratum": "scanned_2002on", "half": "test",
                 "gold": "Член 9 од законот", "decided_by": "keyers 1 and 2 agree", "unreadable": False, "no_text": False,
                 "keyers": {"k1": "Член 9 од законот", "k2": "Член 9 од законот"}})
    rows.append({"id": "c1", "issue": "rm-2010-001", "pid": "cccccccccccc-0002", "set": "control", "stratum": "born_digital_control",
                 "half": None, "gold": "во сила", "layer_text": "во сила", "decided_by": "keyers 1 and 2 agree", "unreadable": False,
                 "no_text": False, "keyers": {"k1": "во сила", "k2": "во сила"}})
    return rows


def test_every_benchmark_runs(tmp_path):
    truth, bench, out = tmp_path / "truth", tmp_path / "bench", tmp_path / "out"
    write_jsonl(truth / "lines.jsonl", truth_rows())
    write_jsonl(truth / "held_out_tokens.jsonl", [{"id": "g1", "token": 0, "gold": "Овој"}])
    pages = [{"pid": "aaaaaaaaaaaa-0003", "sha256": "a" * 64, "page": 3, "issue": "srm-1990-012", "era": "old_1990_2001",
              "stratum": "abbyy_rep_1970_89", "half": "dev", "set": "page", "reference": True, "rank": 0,
              "lines": [{"id": f"g{k}", "order": k} for k in range(3)]},
             {"pid": "bbbbbbbbbbbb-0002", "sha256": "b" * 64, "page": 2, "issue": "rm-2010-001", "era": "modern_2002on",
              "stratum": "scanned_2002on", "half": "test", "set": "random", "reference": False, "rank": 0, "lines": [{"id": "g9", "order": None}]}]
    write_jsonl(bench / "pages.jsonl", pages)
    text = {"aaaaaaaaaaaa-0003": "\n".join(PAGE), "bbbbbbbbbbbb-0002": "Член 9 од законот"}
    for reader, change in (("pdf_layer", {}), ("tess_ft", {"Член 5": "Член 6"}), ("indra", {})):
        rows = []
        for pid, t in text.items():
            for a, b in change.items():
                t = t.replace(a, b)
            rows.append({"reader": reader, "pid": pid, "outcome": "ok", "text": t, "passed": True, "fired": [], "refused": False})
        write_jsonl(bench / "readings" / f"{reader}.jsonl", rows)
    write_jsonl(bench / "readings" / "lines" / "line_reader.jsonl", [{"id": f"g{k}", "text": t} for k, t in enumerate(PAGE)] +
                [{"id": "g9", "text": "Член 9 од законот"}])
    graded = []
    for pid, t in text.items():
        g = G.grade_page({"pdf_layer": t, "tess_ft": t, "indra": t}, None, None, era="old_1990_2001", page_class="abbyy_layer")
        graded.append({"pid": pid, **g})
    with gzip.open(bench / "readings" / "graded_pages.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in graded))

    k = keying.run(truth, out)
    assert k["truth"]["char_errors"] == 0 and (out / "truth_undecided.csv").exists()
    rows = page_score.run(truth, bench, out)

    def pooled(rs):
        return next(r for r in rs if r["reader"] == "tess_ft" and r["subset"] == "all" and r["set"] == "all" and r["half"] == "both"
                    and r["by"] == "pooled")
    assert pooled(rows["counted"])["lines"] == 4 and pooled(rows["left out"])["lines"] == 3       # g1 holds a held-out token
    assert pooled(rows["left out"])["cer_located"]["num"] == 1
    assert "WER, held out" in (out / "page_readers.md").read_text(encoding="utf-8")
    T = panel_score.run(truth, bench, out)
    assert len(T["counted"]["gold"]) == 2 + 9 + 4 + 4 and len(T["left out"]["gold"]) == 2 + 9 + 4 + 4 - 1
    assert "pdf_layer + tess_ft + indra" in (out / "panels.md").read_text(encoding="utf-8")
    res = line_score.run(truth, bench, out)
    assert res["counted"]["line_reader"]["all"]["lines"] == 4 and res["left out"]["line_reader"]["all"]["lines"] == 3
    assert res["counted"]["line_reader"]["all"]["cer"]["v"] == 0.0
    g = grade_score.run(truth, bench, out)
    assert g["counted"]["pooled|both"]["tokens"] == 19 and g["left out"]["pooled|both"]["tokens"] == 18
    assert g["counted"]["pooled|both"]["err:agreed"][3] == 0
    from mkgazette.bench.__main__ import main
    main(["all", "--truth", str(truth), "--bench", str(bench), "--out", str(tmp_path / "all")])
    assert (tmp_path / "all" / "grader.md").exists() and (tmp_path / "all" / "keying_error.csv").exists()
    assert json.loads(json.dumps(g))                                                 # plain data
