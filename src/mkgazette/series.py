"""The seven titles the free issues are published under.

The publisher lists every free issue with the title printed on its masthead. Two gazettes are in the collection:
the republic's own gazette (Службен весник), which changed its name with the state, and the Macedonian edition of
the federal Yugoslav gazette (Службен лист), 1945-1991. Each title is given a short code; an issue's id is
`<code>-<year>-<number:03d>`, for example `rm-1995-012`.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Series:
    code: str
    title: str          # as printed and as the publisher's list gives it
    english: str
    gazette: str        # "republic" or "federal"
    years: tuple        # first and last year in the free collection


SERIES = [
    Series("fem", "СЛУЖБЕН ВЕСНИК НА ФЕМ ВО ДФЈ", "Federal Macedonia within Democratic Federal Yugoslavia", "republic", (1945, 1946)),
    Series("nrm", "СЛУЖБЕН ВЕСНИК НА НРМ", "People's Republic of Macedonia", "republic", (1945, 1963)),
    Series("srm", "СЛУЖБЕН ВЕСНИК НА СРМ", "Socialist Republic of Macedonia", "republic", (1963, 1991)),
    Series("rm", "СЛУЖБЕН ВЕСНИК НА РМ", "Republic of Macedonia", "republic", (1991, 2019)),
    Series("rsm", "СЛУЖБЕН ВЕСНИК НА РСМ", "Republic of North Macedonia", "republic", (2019, 2025)),
    Series("fnrj", "СЛУЖБЕН ЛИСТ НА ФНРЈ", "Federal People's Republic of Yugoslavia (Macedonian edition)", "federal", (1945, 1963)),
    Series("sfrj", "СЛУЖБЕН ЛИСТ НА СФРЈ", "Socialist Federal Republic of Yugoslavia (Macedonian edition)", "federal", (1963, 1991)),
]
BY_TITLE = {s.title: s for s in SERIES}
BY_CODE = {s.code: s for s in SERIES}


def issue_id(code: str, year: int, number: int) -> str:
    return f"{code}-{year}-{number:03d}"
