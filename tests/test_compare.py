from mkgazette.compare import (clean, compare_form, comparison_tokens, fold, loose_key, tess_tokens, token_key, tokens,
                               words_only)


def ck(text):
    c, sp = tokens(text)
    return comparison_tokens(c, sp, [token_key(c[a:b]) for a, b in sp])


def test_fold_dashes_quotes_apostrophes():
    assert fold("„Службен  весник“ — 1990") == '"Службен весник" - 1990'
    assert fold(",,Закон''") == '"Закон"'
    assert fold("д’Алембер") == "д'Алембер"
    assert fold("a--b") == "а-b"                       # Latin a is the Cyrillic а; b has no Cyrillic twin
    assert fold("Член 5 ......... 12") == "Член 5 ... 12"


def test_fold_look_alike_letters_only():
    assert fold("XV-1953") == "ХV-1953"                # Latin X is Cyrillic Х; V is not folded
    assert fold("OПШТИНА") == "ОПШТИНА"
    assert fold("0") == "0" and fold("З") == "З"       # a digit and a letter that only resemble each other stay apart
    assert fold("*член*") == "член"
    assert fold("а | б") == "а б"


def test_compare_form():
    assert compare_form("м²") == "м2"
    assert compare_form("Глава I …… 5") == "Глава I ... 5"          # capital I has no Cyrillic twin in the fold
    assert token_key("|") == "|"                       # a token whose form is empty keys as itself


def test_clean_and_tokens():
    assert clean("## Наслов\n**Член 1**").split() == ["Наслов", "Член", "1"]
    assert clean("| а | б |\n|---|---|\n| в | г |").split() == ["а", "б", "в", "г"]
    assert clean("<td>x</td>").split() == ["x"]
    c, sp = tokens("Сл. весник бр. 24/2005, 1.000 ден.")
    assert [c[a:b] for a, b in sp] == ["Сл", ".", "весник", "бр", ".", "24/2005", ",", "1.000", "ден", "."]


def test_loose_keys():
    assert loose_key("ЗAКОН") == "закон"
    assert words_only("Член 5, став 2.") == ["член", "5", "став", "2"]


def test_tess_tokens():
    assert tess_tokens([["Член", 90, 10, 5, 30, 9, 1, 1, 1], ["5.", 90, 50, 5, 9, 9, 1, 1, 1], [" ", 0, 0, 0, 0, 0]]) == [
        ("Член", [10, 5, 40, 14]), ("5", [50, 5, 59, 14]), (".", [50, 5, 59, 14])]
    assert tess_tokens([["без", 50]]) == [("без", None)]


def test_comparison_tokens_join_only_a_line_end_break():
    keys, groups, flags = ck("наредба и од-\nредбите на")
    assert keys == ["наредба", "и", "одредбите", "на"]
    assert groups[2] == [2, 3, 4]
    assert [flags.get(i) for i in range(6)] == [None, None, "head", "mark", "tail", None]
    assert ck("ЗАМЕ-\nНИК")[0] == ["ЗАМЕНИК"]                       # capitals
    assert ck("Броз-\nТито")[0] == ["Броз", "-", "Тито"]            # a capital after a lower-case letter: a name
    assert ck("Страна 398-\nБрој")[0] == ["Страна", "398", "-", "Број"]
    assert ck("повре- мено")[0] == ["повре", "-", "мено"]           # no line break: left as it is
    assert ck("налив-пера")[0] == ["налив-пера"]
    assert ck("од­\nредбите")[0] == ["одредбите"]              # soft hyphen
    assert ck("про-\nсвет-\nно")[0] == ["просветно"]
    assert ck("од-  \n  редбите")[0] == ["одредбите"]
