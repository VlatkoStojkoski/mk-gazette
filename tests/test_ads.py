from mkgazette import ads


def test_heading_variants():
    assert ads.is_heading("ОГЛАСЕН ДЕЛ")
    assert ads.is_heading("О г л а с е н  д е л")
    assert ads.is_heading("Опасен дел")
    assert ads.is_heading("OГЛACEH ДEЛ")          # Latin look-alikes
    assert ads.is_heading("Огласен", "дел")
    assert ads.is_heading("ОГЛАСИ")
    assert not ads.is_heading("Огласен", "закон")
    assert not ads.is_heading("Член 5 од Законот за огласување на прописите")
    assert not ads.is_heading("")


def test_cut_at_heading():
    lines = ["Член 3", "Овој закон влегува во сила.", "ОГЛАСЕН ДЕЛ", "Судски огласи"]
    assert ads.cut_at_heading(lines) == 2
    assert ads.cut_at_heading(lines[:2]) is None


def test_parts_tile_and_keep_lines():
    issue = "fem-1945-001"
    ps = ads.parts(issue)
    assert ps and ps[0][1] == 1
    for (_, _, b), (_, a, _) in zip(ps, ps[1:]):
        assert a == b + 1
    # a page with no ads part anywhere near keeps every line
    assert ads.keep_lines(issue, 1, ["a", "b"]) == 2


def test_ads_pages_of_an_issue_with_ads():
    issue = next(i for i, ps in ads._parts().items() if any(p == "ads" for p, _, _ in ps))
    pages = ads.ads_pages(issue)
    assert pages
    p = min(pages)
    assert ads.keep_lines(issue, p, ["x"]) == 0
    if p - 1 >= 1:
        assert ads.keep_lines(issue, p - 1, ["Член 1", "ОГЛАСЕН ДЕЛ", "оглас"]) == 1


def test_leaks():
    assert ads.leaks("Се огласува за неважечка лична карта бр. 123")
    assert ads.leaks("Свидетелството ... се огласува за неважно.")
    assert ads.leaks("ПРОМЕНИ НА ИМИЊА")
    assert not ads.leaks("Закон за личната карта")
