# ADR-0703: Long checkpointed runs append to a journal between two manifests

- Status: Accepted
- Date: 2026-12-27
- Builds on: ADR-0350, ADR-0359

## Context

`run_blocks` rewrites the whole manifest for every finished block. ADR-0350 measured what that
costs and named the remedy, an append-only journal with compaction. On this machine 2,000 blocks
with trivial results take 14.6 s, almost all of it for writing. The time grows with the square
of the number of blocks.

## Decision

1. **A second file.** Between two writes of the manifest every finished block is one line in
   `<manifest>.journal`. The line is written and forced to the disk before the block counts as
   finished, as the manifest was before.
2. **When the manifest is written.** For each of the first 32 blocks, then whenever the number of
   blocks has doubled, for the last block, and when a run ends with an error or is cancelled.
   The journal is removed after that. All manifests together hold at most about twice as many
   blocks as the run. Short runs behave as before.
3. **Each line has a digest** of its text and of the digest of the line before. A changed,
   missing, repeated or moved line is an error. Only the end is treated differently: a killed
   process can leave an incomplete last line. It is dropped, and its block runs again.
4. **The first line names the run** by a digest of its settings. A journal of another run is
   refused.
5. **The next start** reads both files, writes one manifest and removes the journal before it runs
   a block. If a process ends between these two steps, the blocks are in both files; their
   digests must agree.
6. **Without its manifest a journal is given up.** Whoever removes the manifest wants to start
   again.
7. `checkpoint_status` counts the blocks of both files. The new field `journaled` names those that
   the manifest does not have yet.

The format of the manifest does not change, and a manifest of an earlier version is read as before.
At the end of a run the manifest has the same bytes as with the old rule.

## Consequences

Serial run, trivial results, one machine:

| Blocks | Before | After |
|---:|---:|---:|
| 250 | 1.0 s | 0.2 s |
| 500 | 2.1 s | 0.3 s |
| 1,000 | 4.7 s | 0.4 s |
| 2,000 | 14.6 s | 0.8 s |
| 4,000 | 49.0 s | 1.5 s |

- The time per block no longer depends on the number of blocks.
- Runs of 1,500 blocks were killed 400 times at random moments and continued. No finished block was
  lost; in 266 cases a part of them was in the journal only. No last line was incomplete, because
  a line is one call of the system. The tests cut the file at every byte instead.
- A manifest that is copied while a run is going on needs its journal beside it. Without the
  journal it lacks up to half of the blocks, which then run again.
- One change cannot be told from a killed process: if the end of the second last line is
  damaged, the last two lines look like one incomplete line. Both blocks run again.
