"""The journal between two writes of a checkpoint manifest (ADR-0703)."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from uncertis.core import (
    BlockRunCancelled,
    CheckpointError,
    RandomStream,
    checkpoint_status,
    parallel_executor,
    run_blocks,
)
from uncertis.core._journal import Journal, JournalError, journal_path, read_journal

#: The other processes import the same package as this one.
SRC = Path(parallel_executor.__file__).resolve().parents[2]
FEW = parallel_executor._JOURNAL_FROM


def draw(index: int, stream: RandomStream) -> list[float]:
    """Return two numbers of the stream of a block."""
    return [float(index), stream.generator().random()]


class Interrupted(BaseException):
    """Stands for the end of the process: no handler of the run may see a block."""


class WithFolder(unittest.TestCase):
    """A test with a folder of its own."""

    def setUp(self) -> None:
        """Make the folder."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "run.json"
        self.journal = journal_path(self.path)

    def run_all(self, count: int, task: Any = draw, **options: Any) -> Any:
        """Run the blocks with the checkpoint of this test."""
        known = {"root_seed": 7, "checkpoint": self.path, "config_digest": "a"}
        return run_blocks(task, count, **{**known, **options})

    def broken_off(self, count: int, after: int, **options: Any) -> None:
        """Run until ``after`` blocks are stored; then nothing more is written."""
        stored = 0
        real_append, real_write = Journal.append, parallel_executor._write_atomic

        def append(journal: Journal, entry: dict[str, Any]) -> None:
            nonlocal stored
            if stored >= after:
                raise Interrupted
            real_append(journal, entry)
            stored += 1

        def write(path: Path, text: str) -> None:
            nonlocal stored
            if stored >= after:
                raise Interrupted
            real_write(path, text)
            stored += 1

        with (
            mock.patch.object(Journal, "append", append),
            mock.patch.object(parallel_executor, "_write_atomic", write),
            self.assertRaises(Interrupted),
        ):
            self.run_all(count, **options)


class LongRuns(WithFolder):
    """Runs with more blocks than fit into a manifest that is always rewritten."""

    def test_the_result_and_the_manifest_are_those_of_a_run_without_journal(
        self,
    ) -> None:
        """Only the way there is different."""
        found = self.run_all(150)
        text = self.path.read_text("utf-8")
        self.assertFalse(self.journal.exists())
        self.path.unlink()
        with mock.patch.object(parallel_executor, "_JOURNAL_FROM", 10**9):
            expected = self.run_all(150)
        self.assertEqual(found.results, expected.results)
        self.assertEqual(text, self.path.read_text("utf-8"))

    def test_the_work_grows_in_proportion_to_the_blocks(self) -> None:
        """All bytes that are written, for 100 to 1,600 blocks."""
        shares = []
        for count in (100, 400, 1600):
            written = 0
            real_write = parallel_executor._write_atomic
            real_append = Journal.append

            def write(path: Path, text: str, real: Any = real_write) -> None:
                nonlocal written
                written += len(text)
                real(path, text)

            def append(journal: Journal, entry: Any, real: Any = real_append) -> None:
                nonlocal written
                written += 72 + len(json.dumps(entry))
                real(journal, entry)

            with (
                mock.patch.object(parallel_executor, "_write_atomic", write),
                mock.patch.object(Journal, "append", append),
                mock.patch.object(os, "fsync", lambda _: None),
            ):
                self.run_all(count)
            shares.append(written / self.path.stat().st_size)
            self.path.unlink()
        # The first 32 writes weigh less, the longer the run is.
        self.assertGreater(shares[0], shares[2])
        self.assertLess(shares[2], 4.5)

    def test_short_runs_have_no_journal(self) -> None:
        """Up to 32 blocks the manifest is complete at every moment."""
        with mock.patch.object(Journal, "append", side_effect=AssertionError):
            self.run_all(FEW)
        for after in (1, 5, FEW - 1):
            self.path.unlink()
            self.broken_off(FEW, after)
            self.assertEqual(checkpoint_status(self.path).journaled, ())
            self.assertEqual(checkpoint_status(self.path).finished, tuple(range(after)))

    def test_a_run_that_breaks_off_anywhere_continues(self) -> None:
        """Every number of stored blocks, in manifest and journal together."""
        expected = self.run_all(80)
        text = self.path.read_text("utf-8")
        for after in range(80):
            with self.subTest(after=after):
                self.path.unlink()
                self.broken_off(80, after)
                if after:
                    status = checkpoint_status(self.path)
                    self.assertEqual(status.finished, tuple(range(after)))
                    self.assertEqual(status.gaps, tuple(range(after, 80)))
                    self.assertEqual(bool(status.journaled), self.journal.exists())
                found = self.run_all(80)
                self.assertEqual(found.computed, tuple(range(after, 80)))
                self.assertEqual(found.results, expected.results)
                self.assertEqual(self.path.read_text("utf-8"), text)
                self.assertFalse(self.journal.exists())

    def test_threads_finish_in_another_order(self) -> None:
        """The journal does not need the blocks in their order."""
        expected = self.run_all(120).results
        self.path.unlink()
        found = self.run_all(120, executor="thread", workers=4)
        self.assertEqual(found.results, expected)
        self.assertEqual(checkpoint_status(self.path).gaps, ())

    def test_a_cancelled_run_leaves_a_complete_manifest(self) -> None:
        """The blocks of the journal move to the manifest before the error."""
        seen = 0

        def cancel() -> bool:
            nonlocal seen
            seen += 1
            return seen > 50

        with self.assertRaises(BlockRunCancelled):
            self.run_all(100, cancel=cancel)
        self.assertFalse(self.journal.exists())
        self.assertEqual(checkpoint_status(self.path).finished, tuple(range(50)))

    def test_attempts_are_in_the_journal(self) -> None:
        """A block that failed once keeps its record when the process ends."""
        failed: set[int] = set()

        def fails_once(index: int, stream: RandomStream) -> int:
            """Raise an error at the first attempt of two blocks."""
            if index in (3, FEW + 2) and index not in failed:
                failed.add(index)
                raise OSError("busy")
            return index

        self.broken_off(80, FEW + 5, task=fails_once, retries=1)
        status = checkpoint_status(self.path)
        self.assertEqual(status.journaled, tuple(range(FEW, FEW + 5)))
        expected = [
            (3, 1, "failed"),
            (3, 2, "ok"),
            (FEW + 2, 1, "failed"),
            (FEW + 2, 2, "ok"),
        ]
        found = [(a.block, a.attempt, a.outcome) for a in status.attempts]
        self.assertEqual(found, expected)
        run = self.run_all(80, task=fails_once, retries=1)
        found = [(a.block, a.attempt, a.outcome) for a in run.attempts]
        self.assertEqual(found, expected)


class Damage(WithFolder):
    """What a journal looks like after a crash, and after something worse."""

    def setUp(self) -> None:
        """Break a run off with a few blocks in its journal."""
        super().setUp()
        self.broken_off(80, FEW + 4)
        self.data = self.journal.read_bytes()
        run = parallel_executor._run_digest(json.loads(self.path.read_text("utf-8")))
        self.run_name = run
        self.entries = read_journal(self.path, run)
        self.assertEqual([e["block"] for e in self.entries], list(range(FEW, FEW + 4)))

    def test_cut_off_at_every_byte(self) -> None:
        """All complete lines are read, and no error is raised."""
        for size in range(len(self.data) + 1):
            self.journal.write_bytes(self.data[:size])
            found = read_journal(self.path, self.run_name)
            complete = max(0, self.data[:size].count(b"\n") - 1)
            self.assertEqual(found, self.entries[:complete])

    def test_every_changed_byte_is_noticed(self) -> None:
        """A change is an error, or the end of the journal is left out."""
        last = self.data.rstrip(b"\n").rindex(b"\n") + 1
        for at in range(len(self.data)):
            changed = bytearray(self.data)
            changed[at] ^= 1 + at % 255
            self.journal.write_bytes(changed)
            if at < last - 1:
                with self.assertRaisesRegex(JournalError, "damaged in line"):
                    read_journal(self.path, self.run_name)
            else:
                # Without the end of a line the last two lines are one.
                kept = self.entries[: -1 if at >= last else -2]
                self.assertEqual(read_journal(self.path, self.run_name), kept)

    def test_missing_repeated_and_moved_lines(self) -> None:
        """The digest of a line covers the line before."""
        a, *lines = self.data.splitlines(keepends=True)
        for parts in (
            [a, *lines[1:]],
            [a, lines[0], lines[0], *lines[1:]],
            [a, lines[1], lines[0], *lines[2:]],
            lines,
        ):
            self.journal.write_bytes(b"".join(parts))
            with self.assertRaises(JournalError):
                read_journal(self.path, self.run_name)
            with self.assertRaises(CheckpointError):
                self.run_all(80)
            with self.assertRaises(CheckpointError):
                checkpoint_status(self.path)

    def test_the_journal_of_another_run_is_refused(self) -> None:
        """Its blocks came from other settings."""
        journal = Journal(self.path, "another")
        journal.append({"block": 40, "digest": "", "result": 0.0})
        with self.assertRaisesRegex(CheckpointError, "belongs to another run"):
            self.run_all(80)

    def test_an_unknown_version_and_malformed_entries_are_refused(self) -> None:
        """A later format is not guessed at."""
        from uncertis.core import _journal

        with mock.patch.object(_journal, "VERSION", 2):
            Journal(self.path, self.run_name).append(self.entries[0])
        with self.assertRaisesRegex(CheckpointError, "unknown version"):
            self.run_all(80)
        for entry in (
            {"digest": "", "result": 0.0},
            {"block": 99, "digest": "", "result": 0.0},
            {"block": 40, "digest": "", "result": 0.0},
            {"block": 40, "result": 0.0},
        ):
            Journal(self.path, self.run_name).append(entry)
            with self.assertRaises(CheckpointError):
                self.run_all(80)

    def test_another_result_for_a_block_of_the_manifest_is_refused(self) -> None:
        """The two files must agree where both have a block."""
        entry = {**self.entries[0], "block": 5}
        Journal(self.path, self.run_name).append(entry)
        with self.assertRaisesRegex(CheckpointError, "block 5 differs"):
            self.run_all(80)

    def test_the_end_between_manifest_and_journal(self) -> None:
        """The manifest has the blocks already when the journal is still there."""
        self.run_all(80)
        self.journal.write_bytes(self.data)
        self.assertEqual(checkpoint_status(self.path).journaled, ())
        self.assertEqual(self.run_all(80).computed, ())

    def test_a_journal_without_its_manifest_is_given_up(self) -> None:
        """Whoever removes the manifest wants to start again."""
        self.path.unlink()
        self.assertEqual(self.run_all(20).resumed, ())
        self.assertFalse(self.journal.exists())

    def test_a_full_disk(self) -> None:
        """The error carries the finished blocks; the stored ones are not lost."""
        self.journal.unlink()
        self.path.unlink()
        calls = 0

        def fails(_: int) -> None:
            nonlocal calls
            calls += 1
            if calls > FEW + 6:
                raise OSError(28, "No space left on device")

        with (
            mock.patch.object(os, "fsync", fails),
            self.assertRaisesRegex(CheckpointError, "cannot write journal") as caught,
        ):
            self.run_all(80)
        completed = caught.exception.completed
        self.assertEqual(sorted(completed), list(range(FEW + 6)))
        self.assertLessEqual(set(completed), set(checkpoint_status(self.path).finished))
        self.assertEqual(self.run_all(80).results[-1][0], 79.0)


SCRIPT = """
import sys
from uncertis.core import run_blocks

def task(index, stream):
    sys.stdout.write(f"{index}\\n")
    sys.stdout.flush()
    return [index, stream.generator().random()]

run_blocks(task, 400, root_seed=3, checkpoint=sys.argv[1], config_digest="k")
print("done", flush=True)
"""


class Killed(WithFolder):
    """A process that is killed at a random moment."""

    def test_no_finished_block_is_lost(self) -> None:
        """A block starts after the one before it was stored."""
        stream = random.Random(5)
        env = {**os.environ, "PYTHONPATH": str(SRC)}
        for _ in range(6):
            stop = stream.randint(1, 399)
            command = [sys.executable, "-c", textwrap.dedent(SCRIPT), str(self.path)]
            with subprocess.Popen(
                command, stdout=subprocess.PIPE, text=True, env=env
            ) as process:
                assert process.stdout is not None
                started = -1
                for line in process.stdout:
                    if line.strip() == "done":
                        break
                    started = int(line)
                    if started >= stop:
                        break
                process.kill()
            if started < 1:
                continue
            finished = checkpoint_status(self.path).finished
            self.assertLessEqual(set(range(started)), set(finished))
        with mock.patch.object(sys, "stdout"):
            found = run_blocks(
                lambda index, stream: [index, stream.generator().random()],
                400,
                root_seed=3,
                checkpoint=self.path,
                config_digest="k",
            )
        expected = run_blocks(
            lambda index, stream: [index, stream.generator().random()], 400, root_seed=3
        )
        self.assertEqual(found.results, expected.results)
        self.assertGreater(len(found.resumed), 0)


if __name__ == "__main__":
    unittest.main()
