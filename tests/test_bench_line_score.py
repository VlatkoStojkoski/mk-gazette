from mkgazette.bench import line_score as L


def test_line_counts():
    c = L.line_counts("Член 12 од Законот за меѓународни", "Член 13 од Законот за мегународни")
    assert c["chars"] == 33 and c["char_err"] == 2 and c["words"] == 6 and c["word_err"] == 2
    assert c["digit_tok"] == 1 and c["digit_tok_err"] == 1 and c["letter_tok"] == 5 and c["letter_tok_err"] == 1
    assert c["rare"] == 1 and c["rare_err"] == 1 and c["rare_err_ѓ"] == 1 and c["rare_false"] == 0
    c = L.line_counts("кука", "куќа")
    assert c["rare"] == 0 and c["rare_false"] == 1
    c = L.line_counts("ќе биде 12", "ке биде 12")
    assert c["rare_tok"] == 1 and c["rare_tok_err"] == 1 and c["digit_tok_err"] == 0


def truth():
    return {f"g{i}": {"id": f"g{i}", "set": "random", "gold": "Член 12 ќе биде", "pid": f"p{i // 4}", "half": "dev" if i % 2 else "test",
                      "issue": "rm-1995-001" if i < 20 else "rm-2010-001", "stratum": "s"} for i in range(40)}


def test_truth_lines_leave_out():
    t = truth()
    t["g0"]["gold"] = None
    t["g1"]["no_text"] = True
    t["c"] = {"id": "c", "set": "control", "gold": "x"}
    rows, left = L.truth_lines(t, {("g2", 0)})
    assert len(rows) == 37 and left == {"undecided": 1, "no text or unreadable": 1, "blind control": 1, "holds a held-out token": 1}
    assert rows[0]["era"] in ("old_1990_2001", "modern_2002on")


def test_score_and_table():
    rows, _ = L.truth_lines(truth())
    reads = {f"g{i}": ("Член 12 ќе биде" if i % 4 else "Член 72 ке биде") for i in range(39)}
    s = L.score(rows, reads, L.by_half_era)
    assert s["missing"] == 1 and s["all"]["lines"] == 40 and s["all"]["clusters"] == 10
    assert s["all"]["cer"]["lo"] <= s["all"]["cer"]["v"] <= s["all"]["cer"]["hi"]
    assert s["by"]["test old_1990_2001"]["digit"]["k"] == 5
    assert "| r | all | 40 |" in L.table({"r": s})
    assert L.flat("r", "all", s["all"])["cer_n"] == s["all"]["cer"]["n"]
