"""Source fetching: the provenance chain one level behind the strata table.

No test here touches the network. ``download_source`` takes an ``opener``, so the
transport is injected and the tests exercise the parts that actually carry risk: partial
transfers, size drift against the registry, and whether the manifest preserves the
provenance of files it was not asked about.

The behaviour most worth pinning is that a *failed* download leaves nothing at the
destination path. A truncated file sitting where a complete one belongs is the failure
mode that silently builds a strata table from half a dataset, and no later stage can
detect it.
"""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path

import pytest

from litdepth.strata.fetch import (
    MANIFEST_NAME,
    SIZE_TOLERANCE,
    FetchError,
    FetchResult,
    download_source,
    fetch_sources,
    load_manifest,
    sha256_file,
    verify_local_file,
    write_manifest,
)
from litdepth.strata.sources import Source


def make_source(**overrides) -> Source:
    base = {
        "key": "testsrc",
        "filename": "test_source.txt",
        "url": "https://example.invalid/test_source.txt",
        "purpose": "a test source",
        "verified": True,
        "verified_on": "2026-12-15",
        "size_bytes": 1000,
    }
    base.update(overrides)
    return Source(**base)


def opener_for(payload: bytes):
    """An opener that serves fixed bytes."""

    def _open(url: str):
        return io.BytesIO(payload)

    return _open


def failing_opener(exc: Exception):
    def _open(url: str):
        raise exc

    return _open


class TruncatingStream(io.BytesIO):
    """Serves some bytes, then raises — a transfer that dies mid-flight."""

    def __init__(self, payload: bytes, fail_after: int):
        super().__init__(payload)
        self._fail_after = fail_after
        self._served = 0

    def read(self, size: int = -1) -> bytes:  # type: ignore[override]
        if self._served >= self._fail_after:
            raise OSError("connection reset")
        block = super().read(size)
        self._served += len(block)
        return block


class TestDownloadSource:
    def test_downloads_and_hashes(self, tmp_path):
        payload = b"x" * 1000
        result = download_source(make_source(), tmp_path, opener=opener_for(payload))
        assert result.status == "downloaded"
        assert result.bytes == 1000
        assert result.sha256 == sha256_file(tmp_path / "test_source.txt")
        assert (tmp_path / "test_source.txt").read_bytes() == payload
        assert result.size_ok is True
        assert result.fetched_at

    def test_creates_the_destination_directory(self, tmp_path):
        root = tmp_path / "deep" / "nested"
        result = download_source(make_source(), root, opener=opener_for(b"y" * 1000))
        assert result.status == "downloaded"
        assert (root / "test_source.txt").exists()

    def test_leaves_no_part_file_behind_on_success(self, tmp_path):
        download_source(make_source(), tmp_path, opener=opener_for(b"z" * 1000))
        assert not list(tmp_path.glob("*.part"))

    def test_a_dead_transfer_leaves_nothing_at_the_destination(self, tmp_path):
        """The important one: a half-transfer must not look like a complete file."""
        source = make_source()

        def _open(url: str):
            return TruncatingStream(b"a" * 1000, fail_after=200)

        result = download_source(source, tmp_path, opener=_open)
        assert result.status == "failed"
        assert "transfer failed" in result.detail
        assert not (tmp_path / "test_source.txt").exists()
        assert not list(tmp_path.glob("*.part"))

    def test_reports_a_connection_failure_without_creating_a_file(self, tmp_path):
        result = download_source(
            make_source(),
            tmp_path,
            opener=failing_opener(urllib.error.URLError("no route to host")),
        )
        assert result.status == "failed"
        assert "could not open" in result.detail
        assert not (tmp_path / "test_source.txt").exists()

    def test_rejects_an_empty_body(self, tmp_path):
        result = download_source(make_source(), tmp_path, opener=opener_for(b""))
        assert result.status == "failed"
        assert "empty body" in result.detail
        assert not (tmp_path / "test_source.txt").exists()

    def test_skips_a_manual_source(self, tmp_path):
        source = make_source(url=None, manual=True, notes="get it by hand")
        result = download_source(source, tmp_path, opener=opener_for(b"unused"))
        assert result.status == "skipped"
        assert "manual" in result.detail
        assert not (tmp_path / "test_source.txt").exists()

    def test_leaves_an_existing_file_alone(self, tmp_path):
        target = tmp_path / "test_source.txt"
        target.write_bytes(b"original" * 125)
        result = download_source(make_source(), tmp_path, opener=opener_for(b"new" * 400))
        assert result.status == "present"
        assert target.read_bytes().startswith(b"original")
        assert "Pass force" in result.detail

    def test_force_replaces_an_existing_file(self, tmp_path):
        target = tmp_path / "test_source.txt"
        target.write_bytes(b"old" * 400)
        result = download_source(
            make_source(), tmp_path, force=True, opener=opener_for(b"n" * 1000)
        )
        assert result.status == "downloaded"
        assert target.read_bytes() == b"n" * 1000

    def test_accepts_a_source_given_by_key(self, tmp_path):
        """A registry key is accepted as well as a Source object."""
        result = download_source("hgnc", tmp_path, opener=opener_for(b"q" * 17_074_561))
        assert result.status == "downloaded"
        assert result.key == "hgnc"


class TestSizeTripwire:
    def test_a_wildly_different_size_is_refused(self, tmp_path):
        """A file far from its recorded size is a different release, not our file."""
        source = make_source(size_bytes=1_000_000)
        result = download_source(source, tmp_path, opener=opener_for(b"x" * 1000))
        assert result.status == "failed"
        assert result.size_ok is False
        assert not (tmp_path / "test_source.txt").exists()

    def test_the_rejected_bytes_are_kept_for_inspection(self, tmp_path):
        """Evidence is preserved as .part, just not promoted to the destination."""
        source = make_source(size_bytes=1_000_000)
        result = download_source(source, tmp_path, opener=opener_for(b"x" * 1000))
        part = tmp_path / "test_source.txt.part"
        assert part.exists()
        assert result.path == str(part)
        assert "NOT moved" in result.detail

    def test_modest_growth_is_accepted(self, tmp_path):
        """These resources grow between releases; the tripwire is for material change."""
        source = make_source(size_bytes=1000)
        grown = int(1000 * (1 + SIZE_TOLERANCE / 2))
        result = download_source(source, tmp_path, opener=opener_for(b"x" * grown))
        assert result.status == "downloaded"
        assert result.size_ok is True

    def test_no_recorded_size_means_no_verdict(self, tmp_path):
        source = make_source(size_bytes=None)
        result = download_source(source, tmp_path, opener=opener_for(b"x" * 50))
        assert result.status == "downloaded"
        assert result.size_ok is None
        assert "no recorded size" in result.detail


class TestVerifyLocalFile:
    def test_hashes_a_present_file(self, tmp_path):
        (tmp_path / "test_source.txt").write_bytes(b"c" * 1000)
        result = verify_local_file(make_source(), tmp_path)
        assert result.status == "present"
        assert result.bytes == 1000
        assert result.size_ok is True
        assert len(result.sha256) == 64

    def test_reports_an_absent_file(self, tmp_path):
        result = verify_local_file(make_source(), tmp_path)
        assert result.status == "failed"
        assert "not present" in result.detail

    def test_flags_a_present_file_of_the_wrong_size(self, tmp_path):
        (tmp_path / "test_source.txt").write_bytes(b"c" * 10)
        result = verify_local_file(make_source(size_bytes=1_000_000), tmp_path)
        assert result.size_ok is False


class TestFetchSources:
    def test_report_mode_transfers_nothing(self, tmp_path):
        results = fetch_sources(["hgnc", "goa_human"], tmp_path)
        assert {r.status for r in results} == {"would-fetch"}
        assert not list(tmp_path.iterdir())

    def test_report_mode_hashes_what_is_already_there(self, tmp_path):
        (tmp_path / "hgnc_complete_set.txt").write_bytes(b"h" * 17_000_000)
        results = fetch_sources(["hgnc"], tmp_path)
        assert results[0].status == "present"
        assert results[0].sha256

    def test_report_mode_marks_manual_sources_skipped(self, tmp_path):
        results = fetch_sources(["pharos_tdl"], tmp_path)
        assert results[0].status == "skipped"

    def test_download_mode_fetches(self, tmp_path):
        results = fetch_sources(
            ["string_info"], tmp_path, download=True, opener=opener_for(b"s" * 1_970_090)
        )
        assert results[0].status == "downloaded"
        assert (tmp_path / "9606.protein.info.v12.0.txt.gz").exists()

    def test_defaults_to_every_source(self, tmp_path):
        from litdepth.strata.sources import SOURCES

        results = fetch_sources(None, tmp_path)
        assert len(results) == len(SOURCES)

    def test_rejects_an_unknown_key(self, tmp_path):
        with pytest.raises(FetchError, match="unknown source"):
            fetch_sources(["not_a_source"], tmp_path)


class TestManifest:
    def test_records_a_download(self, tmp_path):
        results = fetch_sources(
            ["string_info"], tmp_path, download=True, opener=opener_for(b"s" * 1_970_090)
        )
        path = write_manifest(results, tmp_path)
        payload = json.loads(path.read_text())
        entry = payload["sources"]["string_info"]
        assert entry["bytes"] == 1_970_090
        assert len(entry["sha256"]) == 64
        assert entry["url"].endswith("9606.protein.info.v12.0.txt.gz")
        assert payload["updated_at"]

    def test_merging_preserves_other_entries(self, tmp_path):
        """Re-fetching one source must not erase the provenance of the other ten."""
        first = fetch_sources(
            ["string_info"], tmp_path, download=True, opener=opener_for(b"s" * 1_970_090)
        )
        write_manifest(first, tmp_path)
        second = fetch_sources(
            ["hgnc"], tmp_path, download=True, opener=opener_for(b"h" * 17_074_561)
        )
        write_manifest(second, tmp_path)

        payload = json.loads((tmp_path / MANIFEST_NAME).read_text())
        assert set(payload["sources"]) == {"string_info", "hgnc"}

    def test_failed_downloads_are_not_recorded(self, tmp_path):
        """The manifest is a record of bytes we have, not bytes we tried to get."""
        results = [
            FetchResult(key="k", filename="f", path="p", status="failed", detail="nope"),
            FetchResult(key="m", filename="f2", path="p2", status="skipped", detail="manual"),
        ]
        path = write_manifest(results, tmp_path)
        assert json.loads(path.read_text())["sources"] == {}

    def test_load_manifest_is_empty_when_absent(self, tmp_path):
        assert load_manifest(tmp_path) == {"sources": {}}

    def test_load_manifest_rejects_malformed_json(self, tmp_path):
        (tmp_path / MANIFEST_NAME).write_text("{not json")
        with pytest.raises(FetchError, match="not valid JSON"):
            load_manifest(tmp_path)

    def test_load_manifest_rejects_a_non_object(self, tmp_path):
        (tmp_path / MANIFEST_NAME).write_text("[1, 2, 3]")
        with pytest.raises(FetchError, match="should hold an object"):
            load_manifest(tmp_path)

    def test_extra_fields_are_merged(self, tmp_path):
        path = write_manifest([], tmp_path, extra={"goa_release": "2026-11-01"})
        assert json.loads(path.read_text())["goa_release"] == "2026-11-01"

    def test_write_is_atomic_leaving_no_temp_file(self, tmp_path):
        write_manifest([], tmp_path)
        assert not list(tmp_path.glob("*.tmp"))


class TestSha256File:
    def test_matches_hashlib(self, tmp_path):
        import hashlib

        payload = b"some bytes to hash" * 100
        target = tmp_path / "f.bin"
        target.write_bytes(payload)
        assert sha256_file(target) == hashlib.sha256(payload).hexdigest()

    def test_handles_a_file_larger_than_one_chunk(self, tmp_path):
        import hashlib

        payload = b"q" * (3 * (1 << 20) + 17)
        target = tmp_path / "big.bin"
        target.write_bytes(payload)
        assert sha256_file(target) == hashlib.sha256(payload).hexdigest()


class TestDiskSpace:
    def test_sums_only_automatable_sources(self):
        from litdepth.strata.fetch import disk_space_needed
        from litdepth.strata.sources import SOURCES

        total = disk_space_needed()
        expected = sum(s.size_bytes or 0 for s in SOURCES.values() if s.url)
        assert total == expected
        # Manual sources have no recorded size, so they contribute nothing.
        assert disk_space_needed(["pharos_tdl"]) == 0

    def test_restricts_to_the_given_keys(self):
        from litdepth.strata.fetch import disk_space_needed

        assert disk_space_needed(["string_info"]) == 1_970_090


class TestFetchResult:
    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            ("downloaded", True),
            ("present", True),
            ("failed", False),
            ("skipped", False),
            ("would-fetch", False),
        ],
    )
    def test_ok_reflects_whether_we_have_the_bytes(self, status, expected):
        assert FetchResult(key="k", filename="f", path="p", status=status).ok is expected

    def test_serializes(self):
        result = FetchResult(key="k", filename="f", path="p", status="downloaded", bytes=5)
        assert result.to_dict()["bytes"] == 5


def test_module_does_not_reach_the_network_by_default(tmp_path, monkeypatch):
    """Guard: report mode must not open a socket even if a URL is present."""
    import urllib.request

    def explode(*args, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("report mode opened a network connection")

    monkeypatch.setattr(urllib.request, "urlopen", explode)
    results = fetch_sources(None, Path(tmp_path))
    assert results


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestCommittedDigests:
    """docs/strata_sources.sha256 is the only committed record of the bytes used.

    data/ is gitignored, so if this file drifts from the registry it is the
    published strata table that loses its provenance, silently.
    """

    @staticmethod
    def _entries():
        path = REPO_ROOT / "docs" / "strata_sources.sha256"
        out = {}
        for line in path.read_text().splitlines():
            if line.strip():
                digest, _, filename = line.partition("  ")
                out[filename] = digest
        return out

    def test_the_digest_file_exists_and_parses(self):
        entries = self._entries()
        assert entries, "no digests recorded"
        for filename, digest in entries.items():
            assert len(digest) == 64, f"{filename}: not a sha256"
            assert set(digest) <= set("0123456789abcdef"), f"{filename}: not lowercase hex"

    def test_every_digest_names_a_registered_automatable_source(self):
        from litdepth.strata.sources import SOURCES

        registered = {s.filename for s in SOURCES.values() if s.url}
        unknown = set(self._entries()) - registered
        assert not unknown, f"digests for files no source produces: {sorted(unknown)}"

    def test_every_automatable_source_has_a_digest(self):
        """Fetch a new source without recording its digest and this fails."""
        from litdepth.strata.sources import SOURCES

        recorded = set(self._entries())
        # Prefix sources hold many objects behind one URL, so there is no single file
        # for `shasum -c` to check; their pin is the saved bucket listing instead.
        missing = {s.filename for s in SOURCES.values() if s.url and not s.prefix} - recorded
        assert not missing, (
            f"automatable sources with no committed digest: {sorted(missing)}. "
            "Add them to docs/strata_sources.sha256 from data/strata/MANIFEST.json."
        )


class TestPrefixSources:
    """A bucket prefix is not a file, and the single-file fetcher must not treat it as one.

    Without this, `fetch_sources` writes an HTTP body to a path that is a *directory*,
    and the next run tries to sha256 that directory.
    """

    def test_download_skips_a_prefix_source(self, tmp_path):
        from litdepth.strata.fetch import download_source
        from litdepth.strata.sources import SOURCES

        def exploding_opener(url):  # pragma: no cover - must never be called
            raise AssertionError(f"a prefix source must not be fetched as one file: {url}")

        result = download_source(
            SOURCES["wikicrow2_corpus"], tmp_path, opener=exploding_opener
        )
        assert result.status == "skipped"
        assert "bucket prefix" in result.detail

    def test_download_skips_a_prefix_source_whose_directory_exists(self, tmp_path):
        """The `present` branch would sha256 a directory. Order of checks matters."""
        from litdepth.strata.fetch import download_source
        from litdepth.strata.sources import SOURCES

        (tmp_path / "wikicrow2").mkdir()
        result = download_source(SOURCES["wikicrow2_corpus"], tmp_path)
        assert result.status == "skipped"

    def test_report_skips_a_prefix_source_whose_directory_exists(self, tmp_path):
        from litdepth.strata.fetch import fetch_sources

        (tmp_path / "wikicrow2").mkdir()
        results = fetch_sources(["wikicrow2_corpus"], tmp_path, download=False)
        assert [r.status for r in results] == ["skipped"]

    def test_every_prefix_source_names_its_pin(self):
        from litdepth.strata.sources import SOURCES

        for source in SOURCES.values():
            if source.prefix and source.required_for:
                assert "listing" in source.notes, (
                    f"{source.key} is a prefix source powering an axis, so its notes must "
                    "name the listing that pins it; there is no single-file digest."
                )
