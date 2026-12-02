"""Get the PDFs, checked against the manifest's SHA-256.

Two sources:
  hf        (default) the dataset copy on Hugging Face: fast, and no load on the publisher
  official  the publisher's own site, https://slvesnik.com.mk/Issues/<FileName>.pdf, one request at a time,
            1.5 s apart; stops at the first sign of a block (403, 429)

Either way a file is kept only if its SHA-256 equals the manifest's, so both give the same bytes. Files land at
<dest>/pdf/<series>/<year>/<issue>.pdf, the same layout as the dataset.
"""
import hashlib
import os
import time
from pathlib import Path

from . import manifest

HF_REPO = os.environ.get("MKGAZETTE_HF_DATASET", "vlatkostoj/mk-gazette")
USER_AGENT = "mk-gazette/1.0 (reproducing a public research dataset)"
PAUSE = 1.5
RETRY_WAITS = (10, 30, 90)


def select(rows, series=None, years=None, issues=None):
    out = []
    for r in rows:
        if r["status"] != "ok":
            continue
        if series and r["series"] not in series:
            continue
        if years and not (years[0] <= int(r["year"]) <= years[1]):
            continue
        if issues and r["issue"] not in issues:
            continue
        out.append(r)
    return out


def _ok(path: Path, sha: str) -> bool:
    if not path.exists():
        return False
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == sha


def from_hf(rows, dest: Path):
    from huggingface_hub import hf_hub_download
    for i, r in enumerate(rows, 1):
        target = dest / r["hf_path"]
        if _ok(target, r["sha256"]):
            continue
        got = Path(hf_hub_download(HF_REPO, r["hf_path"], repo_type="dataset", local_dir=dest))
        if not _ok(got, r["sha256"]):
            raise SystemExit(f"{r['issue']}: SHA-256 differs from the manifest")
        if i % 100 == 0:
            print(f"{i}/{len(rows)}")


# The publisher's server sends its certificate without the intermediate that signed it, so a standard client
# cannot build the chain. The intermediate (a public Sectigo certificate, valid to 2036) ships with this package
# and is added to the system's trust store for these requests only; the root stays the system's.
INTERMEDIATE = Path(__file__).parent / "certs" / "sectigo-public-server-authentication-ca-ov-r36.pem"


def _context():
    import ssl
    ctx = ssl.create_default_context()
    ctx.load_verify_locations(cafile=str(INTERMEDIATE))
    return ctx


def _get(url):
    """One GET with the standard library: (status, body)."""
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=120, context=_context()) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


def from_official(rows, dest: Path):
    for i, r in enumerate(rows, 1):
        target = dest / r["hf_path"]
        if _ok(target, r["sha256"]):
            continue
        err = ""
        for wait in (0,) + RETRY_WAITS:
            time.sleep(wait)
            try:
                status, body = _get(r["url"])
            except OSError as e:
                if "CERTIFICATE" in str(e):
                    raise SystemExit(f"TLS: {e}")
                err = str(e)
                continue
            if status in (403, 429):
                raise SystemExit(f"the site answered {status} at {r['issue']}: stopping. Try later, or use --source hf.")
            if status >= 500:
                err = f"HTTP {status}"
                continue
            break
        else:
            raise SystemExit(f"{r['issue']}: gave up after retries ({err})")
        if status != 200:
            raise SystemExit(f"{r['issue']}: HTTP {status}")
        if hashlib.sha256(body).hexdigest() != r["sha256"]:
            raise SystemExit(f"{r['issue']}: the site's file differs from the manifest (changed since 2026-10-30?)")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".part")
        tmp.write_bytes(body)
        tmp.rename(target)
        print(f"{i}/{len(rows)} {r['issue']}")
        time.sleep(PAUSE)


def run(dest: Path, source="hf", series=None, years=None, issues=None):
    rows = select(manifest.load(), series, years, issues)
    print(f"{len(rows)} issues to {dest} from {source}")
    (from_hf if source == "hf" else from_official)(rows, dest)
