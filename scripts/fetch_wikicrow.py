#!/usr/bin/env python
"""Fetch the WikiCrow gene-summary corpus and derive the symbol-keyed length index.

WikiCrow is axis 5 (PROJECT_SPEC.md §4.1), and the CellGemma technical report makes it
the most mechanistically direct literature-depth axis available: WikiCrow is 10% of the
model's pretraining mixture, an "auxiliary knowledge base of literature-derived
functional gene summaries for protein-coding genes". Every other axis measures how much
literature *exists* about a gene; this one measures how much of it the model was shown.

Which release, and why it matters more than it looks
---------------------------------------------------
Two public releases sit under ``gs://fh-public/``, and they are not versions of one
measurement. Spearman between their article lengths is **0.13**, and below 500 bytes
their gene sets overlap with Jaccard **0.011**, so the choice of release very nearly
*is* the axis.

``wikicrow/`` (2023-12-08) is **rejected**. That run skipped genes which already had
good Wikipedia articles and left a 217-character boilerplate placeholder instead, so the
best-studied genes get the shortest files: TP53 220 B, EGFR 249 B, KRAS 221 B. Median
length is 232 B across a panel of famous genes against 236 B for C#orf# genes -- no
discrimination, and if anything inverted. It predates the model, which makes it look
like the safer pick; it is not.

``wikicrow2/`` (2024-10-23) is the release that reference [51] of the report
(Skarlinski et al., arXiv:2409.13740) names in its data-availability statement, and it
separates the same panels cleanly: 11,927 B against 3,399 B.

Zero-length articles
--------------------
672 of the 19,249 articles are zero bytes. These are generation failures, not thin
genes -- MYC is one of them -- so the index omits them and the axis reads them as
absent. See ``descriptions.WIKICROW_MIN_CHARS``.

What this writes
----------------
* ``data/strata/wikicrow2_listing.json`` -- the bucket listing, which carries a per-
  object md5. This is the pin: the bucket has no release identifier of its own.
* ``data/strata/wikicrow2/`` -- the corpus, one ``<SYMBOL>.txt`` per gene (gitignored).
* ``data/strata/wikicrow2_index.tsv`` -- ``symbol``/``n_chars``/``n_bytes``/``md5``,
  which is what the strata builder reads, so the table's input is one small hashable
  file rather than 19,249 objects. Same shape as ``scripts/fetch_pharos.py``.

Gene article text is counted, never printed: this script reports lengths and digests.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import csv
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

BUCKET = "fh-public"
PREFIX = "wikicrow2/"
LISTING_API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
OBJECT_BASE = f"https://storage.googleapis.com/{BUCKET}/"

#: Generic client name. Never send the user's identity to a public data host.
USER_AGENT = "litdepth-bench/0.1 (+https://github.com/SurajDhulipalla23/gemma_testing)"

#: Concurrency for 19,249 small objects. Modest on purpose: this is somebody else's
#: public bucket, and the job is minutes either way.
WORKERS = 16


def _get(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as fh:  # noqa: S310 - https only
        return fh.read()


def list_bucket(prefix: str = PREFIX) -> list[dict]:
    """Page the public JSON listing. Carries size and md5 per object."""
    items: list[dict] = []
    token: str | None = None
    while True:
        query = {
            "prefix": prefix,
            "maxResults": "1000",
            "fields": "items(name,size,md5Hash,updated),nextPageToken",
        }
        if token:
            query["pageToken"] = token
        payload = json.loads(_get(f"{LISTING_API}?{urllib.parse.urlencode(query)}"))
        items.extend(payload.get("items", []))
        token = payload.get("nextPageToken")
        if not token:
            return items


def _expected_md5(obj: dict) -> str | None:
    raw = obj.get("md5Hash")
    return base64.b64decode(raw).hex() if raw else None


def _fetch_one(obj: dict, outdir: Path) -> tuple[str, str]:
    """Download one article, verifying it against the bucket's md5. Idempotent."""
    name = obj["name"].rsplit("/", 1)[-1]
    dest = outdir / name
    want = _expected_md5(obj)

    if dest.exists() and want and hashlib.md5(dest.read_bytes()).hexdigest() == want:
        return "cached", name

    for attempt in range(4):
        try:
            body = _get(OBJECT_BASE + obj["name"])
        except Exception as exc:  # noqa: BLE001 - reported per object, never raised
            if attempt == 3:
                return f"error:{type(exc).__name__}", name
            continue
        if want and hashlib.md5(body).hexdigest() != want:
            if attempt == 3:
                # Never promote bytes the bucket does not vouch for.
                return "md5-mismatch", name
            continue
        dest.write_bytes(body)
        return "downloaded", name
    return "error:exhausted", name


def write_index(outdir: Path, listing: list[dict], index_path: Path) -> dict[str, int]:
    """Derive symbol -> length from the downloaded corpus. Lengths in characters."""
    rows: list[dict[str, object]] = []
    counts = {"empty": 0, "missing": 0, "indexed": 0}
    for obj in sorted(listing, key=lambda o: o["name"]):
        name = obj["name"].rsplit("/", 1)[-1]
        if not name.endswith(".txt"):
            continue
        path = outdir / name
        if not path.exists():
            counts["missing"] += 1
            continue
        raw = path.read_bytes()
        if not raw:
            # Recorded, not dropped. An empty object and a missing object are different
            # facts: the empty ones are generation failures concentrated on *deep*
            # genes (MYC among them), while a gene with no object at all is genuinely
            # thin. Dropping the empties here would collapse the two downstream.
            counts["empty"] += 1
        text = raw.decode("utf-8", errors="replace")
        counts["indexed"] += 1 if raw else 0
        rows.append(
            {
                "symbol": name[:-4].upper(),
                "n_chars": len(text),
                "n_bytes": len(raw),
                "md5": hashlib.md5(raw).hexdigest(),
            }
        )

    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = index_path.with_suffix(index_path.suffix + ".tmp")
    with tmp.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["symbol", "n_chars", "n_bytes", "md5"], delimiter="\t"
        )
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(index_path)
    print(f"  indexed {counts['indexed']} articles -> {index_path}")
    if counts["empty"]:
        print(
            f"  {counts['empty']} zero-length articles recorded as n_chars=0 (generation "
            "failures, not thin genes: MYC is among them, and the empty set skews "
            "deep)"
        )
    if counts["missing"]:
        print(f"  WARNING: {counts['missing']} listed objects absent from {outdir}")
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/strata", help="strata data directory")
    parser.add_argument(
        "--download",
        action="store_true",
        help="actually transfer the ~152 MB corpus; without it this only reports",
    )
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args(argv)

    root = Path(args.root)
    outdir = root / "wikicrow2"
    listing_path = root / "wikicrow2_listing.json"
    index_path = root / "wikicrow2_index.tsv"

    print(f"Listing gs://{BUCKET}/{PREFIX} ...")
    listing = list_bucket()
    articles = [o for o in listing if o["name"].endswith(".txt")]
    total = sum(int(o["size"]) for o in articles)
    print(f"  {len(articles)} articles, {total / 1e6:.1f} MB")
    if not articles:
        print("  no articles listed; refusing to write an empty index", file=sys.stderr)
        return 2

    if not args.download:
        print(f"\nReporting only. Re-run with --download to fetch {total / 1e6:.1f} MB.")
        return 0

    root.mkdir(parents=True, exist_ok=True)
    listing_path.write_text(json.dumps(listing, indent=2, sort_keys=True) + "\n")
    print(f"  listing pinned at {listing_path}")

    outdir.mkdir(parents=True, exist_ok=True)
    tally: dict[str, int] = {}
    failures: list[tuple[str, str]] = []
    print(f"Fetching into {outdir} with {args.workers} workers ...")
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_fetch_one, obj, outdir) for obj in articles]
        for done, future in enumerate(cf.as_completed(futures), 1):
            status, name = future.result()
            tally[status] = tally.get(status, 0) + 1
            if status not in {"downloaded", "cached"}:
                failures.append((status, name))
            if done % 5000 == 0:
                print(f"  {done}/{len(articles)}")
    print(f"  {tally}")

    if failures:
        print(f"\n{len(failures)} object(s) failed; the index would be incomplete:")
        for status, name in failures[:20]:
            print(f"    {status}: {name}")
        print("Re-run to retry: completed objects are verified by md5 and skipped.")
        return 2

    counts = write_index(outdir, listing, index_path)
    return 0 if counts["indexed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
