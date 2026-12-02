from mkgazette.bench import pages as P


def lines():
    out = []
    for s in ("a", "b"):
        for h in ("dev", "test"):
            out += [{"id": f"w-{s}{h}{k}", "pid": f"W{s}{h}-0001", "set": "page", "stratum": s, "half": h} for k in range(3)]
            out += [{"id": f"r-{s}{h}{k}", "pid": f"R{s}{h}-{k:04d}", "set": "random", "stratum": s, "half": h} for k in range(12)]
            out.append({"id": f"d-{s}{h}", "pid": f"R{s}{h}-0003", "set": "hard", "stratum": s, "half": h})
            out.append({"id": f"h-{s}{h}", "pid": f"H{s}{h}-0001", "set": "hard", "stratum": s, "half": h})
    return out


def test_choose():
    got = P.choose(lines(), "seed")
    assert [p["set"] for p in got[:4]] == ["page"] * 4 and all(p["reference"] for p in got[:4])
    rnd = [p for p in got if p["set"] == "random"]
    assert len(rnd) == 4 * P.N_RANDOM and sum(p["reference"] for p in rnd) == 4
    assert not any(p["pid"].startswith("H") for p in got)                      # a page with only a hard line is never drawn
    with3 = [p for p in got if p["pid"] == "Radev-0003"]
    assert not with3 or with3[0]["lines"] == ["r-adev3", "d-adev"]
    assert P.choose(lines(), "seed") == got                                       # no state
    assert P.choose(lines(), "other") != got


def test_order_is_seeded():
    a = P.order_key("x-0001", "s")
    assert a == P.order_key("x-0001", "s") and a != P.order_key("x-0001", "t")


def test_cut(tmp_path):
    f = tmp_path / "parts.csv"
    f.write_text("issue,part,first_page,last_page\nrm-1999-001,main,1,30\nrm-1999-001,ads,31,40\n", encoding="utf-8")
    inside, before = P.advertisement_pages(f)
    assert ("rm-1999-001", 31) in inside and ("rm-1999-001", 30) in before and ("rm-1999-001", 29) not in inside | before
    pages = [{"pid": f"x-{p:04d}", "issue": "rm-1999-001", "page": p} for p in (5, 6, 30, 33)]
    ex = tmp_path / "exclude.txt"
    ex.write_text("x-0006  # a reason\n\n", encoding="utf-8")
    assert P.excluded_pages(ex) == {"x-0006": "a reason"}
    kept, dropped = P.cut(pages, inside, before, P.excluded_pages(ex))
    assert [p["page"] for p in kept] == [5]
    assert dropped == {"advertisements part": 1, "page before the advertisements part": 1, "excluded by name": 1}


def test_summary():
    s = P.summary([{"set": "page", "reference": True, "era": "old_1945_1989", "stratum": "a", "half": "dev"}])
    assert s["pages"] == 1 and s["reference"] == 1 and s["by_stratum_half_set"] == {"a|dev|page": 1}
