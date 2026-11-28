# BEHAVIOR — fixed-seed 400-tick baseline

Raw baseline captured before hardening changes. Run used isolated data/sandbox roots.

## Run

- Seed: `74129`
- Tick result: `completed`; ticks `400`; rests `8`; research records `8`.
- Elapsed: `61.31 s`; degraded samples: `0`; tick throughput: `6.52/s`.
- Data bytes: `559827`; checkpoint bytes: `104538`; sandbox bytes: `296`.
- Event decoding: tick operation names become verbs; research reports emit search/fetch/extract/assert/contradict events; each rest emits one `rest` event. Subjects are goal paths, query strings, paper IDs, or episodic memory. A goal path is reconstructed from the logged goal because per-operation outcomes omit the path.

## Raw verb counts

```text
{"assert_belief": 30, "extract_claims": 7, "fetch_paper": 8, "mkdir": 400, "read": 400, "rest": 8, "search_papers": 8, "write": 400}
```

## Raw subject counts

```text
{"\"active inference\"": 2, "\"continual learning\"": 2, "\"intrinsic motivation\"": 2, "\"open-ended learning\"": 2, "2610.35629v1": 7, "2611.02002v1": 7, "2611.13113v1": 7, "2611.14955v1": 5, "2611.19187v1": 5, "2611.22854v1": 1, "2611.33612v1": 6, "2611.34579v1": 7, "episodic-memory": 8, "goals/goal-curiosity": 200, "goals/goal-curiosity/note.md": 400, "goals/goal-safety": 200, "goals/goal-safety/note.md": 400}
```

## Eight 50-tick windows

Entropy is Shannon entropy in bits over action-verb frequencies for that window.

| Window | Actions | Entropy bits | Distinct subjects | Verb counts | Subject set |
|---:|---:|---:|---:|---|---|
| 1 (1–50) | 153 | 1.724195 | 7 | `{"fetch_paper": 1, "mkdir": 50, "read": 50, "rest": 1, "search_papers": 1, "write": 50}` | `"intrinsic motivation", 2611.22854v1, episodic-memory, goals/goal-curiosity, goals/goal-curiosity/note.md, goals/goal-safety, goals/goal-safety/note.md` |
| 2 (51–100) | 159 | 1.915474 | 7 | `{"assert_belief": 5, "extract_claims": 1, "fetch_paper": 1, "mkdir": 50, "read": 50, "rest": 1, "search_papers": 1, "write": 50}` | `"continual learning", 2611.34579v1, episodic-memory, goals/goal-curiosity, goals/goal-curiosity/note.md, goals/goal-safety, goals/goal-safety/note.md` |
| 3 (101–150) | 159 | 1.915474 | 7 | `{"assert_belief": 5, "extract_claims": 1, "fetch_paper": 1, "mkdir": 50, "read": 50, "rest": 1, "search_papers": 1, "write": 50}` | `"open-ended learning", 2611.02002v1, episodic-memory, goals/goal-curiosity, goals/goal-curiosity/note.md, goals/goal-safety, goals/goal-safety/note.md` |
| 4 (151–200) | 157 | 1.872116 | 7 | `{"assert_belief": 3, "extract_claims": 1, "fetch_paper": 1, "mkdir": 50, "read": 50, "rest": 1, "search_papers": 1, "write": 50}` | `"active inference", 2611.19187v1, episodic-memory, goals/goal-curiosity, goals/goal-curiosity/note.md, goals/goal-safety, goals/goal-safety/note.md` |
| 5 (201–250) | 159 | 1.915474 | 7 | `{"assert_belief": 5, "extract_claims": 1, "fetch_paper": 1, "mkdir": 50, "read": 50, "rest": 1, "search_papers": 1, "write": 50}` | `"intrinsic motivation", 2611.13113v1, episodic-memory, goals/goal-curiosity, goals/goal-curiosity/note.md, goals/goal-safety, goals/goal-safety/note.md` |
| 6 (251–300) | 158 | 1.895057 | 7 | `{"assert_belief": 4, "extract_claims": 1, "fetch_paper": 1, "mkdir": 50, "read": 50, "rest": 1, "search_papers": 1, "write": 50}` | `"continual learning", 2611.33612v1, episodic-memory, goals/goal-curiosity, goals/goal-curiosity/note.md, goals/goal-safety, goals/goal-safety/note.md` |
| 7 (301–350) | 159 | 1.915474 | 7 | `{"assert_belief": 5, "extract_claims": 1, "fetch_paper": 1, "mkdir": 50, "read": 50, "rest": 1, "search_papers": 1, "write": 50}` | `"open-ended learning", 2610.35629v1, episodic-memory, goals/goal-curiosity, goals/goal-curiosity/note.md, goals/goal-safety, goals/goal-safety/note.md` |
| 8 (351–400) | 157 | 1.872116 | 7 | `{"assert_belief": 3, "extract_claims": 1, "fetch_paper": 1, "mkdir": 50, "read": 50, "rest": 1, "search_papers": 1, "write": 50}` | `"active inference", 2611.14955v1, episodic-memory, goals/goal-curiosity, goals/goal-curiosity/note.md, goals/goal-safety, goals/goal-safety/note.md` |

## Repetition and goal ledger

- Longest consecutive `(verb, subject)` event run: `5` for `assert_belief` / `2611.34579v1`.
- Unique selected goal IDs observed (created proxy): `2`; selection counts: `{"goal-curiosity": 200, "goal-safety": 200}`.
- Completed goals explicitly recorded: `0`; abandoned goals explicitly recorded: `0`. The baseline ledger has no goal-created/completed/abandoned lifecycle events, so zero means no recorded event, not proof of no completion or abandonment.
- Work/rest transition ratio: `400:8`; rest per work tick: `2.0000%`.

## Gate measurements

- Distinct action verbs: `8` (phase-1 threshold: 12).
- Minimum distinct subjects in a 50-tick window: `7` (phase-1 threshold: 10).
- Mean entropy across windows: `1.878172` bits.
