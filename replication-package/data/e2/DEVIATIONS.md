# E2 deviations from the frozen protocol

Each change after the freeze (commit `16dfcda`, 26 Nov 2026), with its date, the changed path and
the reason (protocol section 11). A run accepts a changed frozen file only if its path is named
here and this file is committed.

## 1. 26 Nov 2026: data/e2/PROTOCOL.md

Section 14 (amendment 1) added: three Claude models as readers, reported as an extra analysis
that counts toward no hypothesis. Written and committed before any study reply exists. Sections
1 to 13 are unchanged; no other frozen file changed; the notices are unchanged. Reason: show the
same decisions with strong hosted readers. The authors' decisions and the pilot are in section 14
and `runs/2026-11-26-e2-claude/report.md`; the added code is fingerprinted in `AMENDMENT-1.json`.

## 2. 27 Nov 2026: Ollama server version (no file changed)

The study's local run (`runs/2026-11-26-e2-study/`) used Ollama 0.40.18; `FREEZE.json` records
0.40.3, the version trial 4 also ran on. The Ollama app updated itself when the Mac was
restarted before the run (26 Nov, about 23:19 local); this was found when the run started and
it was not stopped. The three models' digests are those frozen (each reply's `nu_i`), and
sections 4 and 11 pin the models by digest, not the server version, so the run did not refuse.
A different server version can change sampled replies at the same seed, so the replies may
differ from what 0.40.3 would have given. No frozen file, notice, setting or analysis changed.
Recorded by the authors' decision (27 Nov 2026); the run report is
`runs/2026-11-26-e2-study/report.md`.
