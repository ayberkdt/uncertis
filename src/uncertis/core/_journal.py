"""Journal of a checkpointed run: finished blocks that the manifest lacks (ADR-0703).

The manifest of :func:`~uncertis.core.run_blocks` is one JSON document with a digest
over everything, so it can only be written as a whole. Between two writes the finished
blocks go to a second file beside it, one line for each. A line is written and forced
to the disk before the next block counts as finished.

A line has the form ``<digest> <JSON>``. The digest covers the JSON text and the digest
of the line before, so a line that was changed, removed or moved is noticed. The first
line names the run.

A process can be killed while it writes. Then the last line is incomplete, and only
the last one. :func:`read_journal` drops it; its block runs again. Damage anywhere else
is an error.

References:
    [EQ-RNG-BLOCK-001], [REF-NIST-FIPS-180-4].

"""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from uncertis._scimeta import equation as _equation
from uncertis.core.evidence_records import canonical_json, sha256_digest

__all__ = ["Journal", "JournalError", "journal_path", "read_journal"]

VERSION: Final = 1


class JournalError(ValueError):
    """A journal is damaged or belongs to another run.

    References:
        [EQ-RNG-BLOCK-001].

    """


@_equation("EQ-RNG-BLOCK-001")
def journal_path(manifest: Path) -> Path:
    """Return the path of the journal beside a manifest.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    return manifest.with_name(manifest.name + ".journal")


@_equation("EQ-RNG-BLOCK-001")
def _line(before: str, entry: Mapping[str, Any]) -> tuple[bytes, str]:
    """Return one line and its digest.

    Args:
        before: Digest of the line before, or an empty text.
        entry: Plain finite JSON data.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    text = canonical_json(dict(entry))
    digest = sha256_digest(before + text)
    return f"{digest} {text}\n".encode(), digest


class Journal:
    """The writer of a journal.

    Attributes:
        path: The file.
        entries: Number of blocks written since the last :meth:`clear`.

    References:
        [EQ-RNG-BLOCK-001].

    """

    __slots__ = ("_last", "_run", "entries", "path")

    @_equation("EQ-RNG-BLOCK-001")
    def __init__(self, manifest: Path, run: str) -> None:
        """Keep the names; nothing is written.

        Args:
            manifest: Path of the manifest.
            run: Digest of the settings of the run.

        References:
            [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

        """
        self.path = journal_path(manifest)
        self.entries = 0
        self._run = run
        self._last = ""

    @_equation("EQ-RNG-BLOCK-001")
    def append(self, entry: Mapping[str, Any]) -> None:
        """Write one line and wait until it is on the disk.

        The first line after :meth:`clear` starts a new file.

        Raises:
            OSError: If the file cannot be written. Its last line may be incomplete
                then; the lines before are intact.

        References:
            [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

        """
        head, last = b"", self._last
        if not self.entries:
            head, last = _line("", {"journal_version": VERSION, "run": self._run})
        line, last = _line(last, entry)
        with open(self.path, "ab" if self.entries else "wb") as handle:
            handle.write(head + line)
            handle.flush()
            os.fsync(handle.fileno())
        self.entries += 1
        self._last = last

    @_equation("EQ-RNG-BLOCK-001")
    def clear(self) -> None:
        """Remove the file, because the manifest holds all blocks now.

        A file that cannot be removed does no harm: its blocks are those of the
        manifest, and the next line overwrites it.

        References:
            [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

        """
        with contextlib.suppress(OSError):
            self.path.unlink(missing_ok=True)
        self.entries, self._last = 0, ""


@_equation("EQ-RNG-BLOCK-001")
def _parsed(line: bytes, before: str) -> tuple[dict[str, Any], str] | None:
    """Return the content and the digest of a line, or ``None`` if it is not intact.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    try:
        digest, text = line.decode("utf-8").split(" ", 1)
        if sha256_digest(before + text) != digest:
            return None
        entry = json.loads(text)
    except ValueError:
        return None
    return (entry, digest) if isinstance(entry, dict) else None


@_equation("EQ-RNG-BLOCK-001")
def read_journal(manifest: Path, run: str) -> list[dict[str, Any]]:
    """Return the entries of the journal beside a manifest.

    Args:
        manifest: Path of the manifest.
        run: Digest of the settings that the journal has to belong to.

    Returns:
        The entries in the order in which they were written; none if there is no
        journal. An incomplete last line is left out.

    Raises:
        JournalError: If a line before the last one is damaged, or if the journal
            belongs to another run or another version.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    path = journal_path(manifest)
    try:
        lines = path.read_bytes().split(b"\n")
    except FileNotFoundError:
        return []
    except OSError as error:
        raise JournalError(f"journal {path} is unreadable: {error}") from error
    # Text after the last end of a line is a line that was never finished.
    cut = lines.pop() != b""
    entries: list[dict[str, Any]] = []
    before = ""
    for number, line in enumerate(lines, 1):
        found = _parsed(line, before)
        if found is None:
            if number == len(lines) and not cut:
                break
            raise JournalError(f"journal {path} is damaged in line {number}")
        entry, before = found
        entries.append(entry)
    if not entries:
        return []
    head = entries.pop(0)
    if head.get("journal_version") != VERSION:
        raise JournalError(f"journal {path} has an unknown version")
    if head.get("run") != run:
        raise JournalError(f"journal {path} belongs to another run")
    return entries
