# The publisher's issue lists

The free issues are offered on the publisher's page *Бесплатен пристап до изданија* (free access to issues),
<https://slvesnik.com.mk/besplaten-pristap-do-izdanija.nspx>. Its front end asks two read-only JSON methods:

| Method | Body | Answer |
|---|---|---|
| `POST https://slvesnik.com.mk/FreeIssue/GetIssueYears` | `{}` | the years offered |
| `POST https://slvesnik.com.mk/FreeIssue/GetIssuesByYear` | `{"year": 1995}` | that year's issues by month: number, title, file name |

Each issue's PDF is `GET https://slvesnik.com.mk/Issues/<FileName>.pdf`.

This folder holds every answer exactly as received on 2026-10-30 (83 answers: the year list and one per year,
1944-2025; 1944 is empty). `index.json` gives, for each file, the request, the time it was received and its
SHA-256. Everything in [`../manifest`](../manifest) is derived from these answers and the PDFs they point to.

The answers carry no issue dates (`IssueDate` is .NET's minimum date); an issue's date is printed on its masthead.
