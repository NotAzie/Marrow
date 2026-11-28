# Marrow at tick 4

Generated from the organism's state; nothing here is hand-written.

## Drives

| drive | level |
| --- | --- |
| curiosity | 0.67 |
| energy | 0.27 |
| safety | 0.60 |

## Goals

- `goal-safety` — drive safety at 0.81: 0.19 already satisfied, satisfying it is reversible (progress 0.19, reversibility 1.00, cost 1.81, last progress at tick 0)
- `goal-curiosity` — drive curiosity at 0.64: 0.36 already satisfied, satisfying it is reversible (progress 0.36, reversibility 1.00, cost 1.64, last progress at tick 0)

## Self-model

```json
{
  "kinds": {
    "tick": 4
  },
  "last": {
    "tick": {
      "committed": true,
      "episode": "ep-4",
      "goal": "goal-safety",
      "goal_streak": 1,
      "kind": "tick",
      "outcomes": [
        {
          "observed": "directory ensured",
          "ok": true,
          "op": "mkdir",
          "predicted": "directory ensured"
        },
        {
          "observed": "file unchanged",
          "ok": true,
          "op": "write",
          "predicted": "file unchanged"
        },
        {
          "observed": "file read",
          "ok": true,
          "op": "read",
          "predicted": "file read"
        }
      ],
      "steps": 3,
      "tick": 4
    }
  },
  "last_kind": "tick",
  "observations": 4,
  "skills": {
    "mkdir": {
      "accuracy": 1.0,
      "attempts": 4,
      "correct": 4,
      "last_correct": true,
      "learning_progress": 0.0
    },
    "read": {
      "accuracy": 1.0,
      "attempts": 4,
      "correct": 4,
      "last_correct": true,
      "learning_progress": 0.0
    },
    "write": {
      "accuracy": 1.0,
      "attempts": 4,
      "correct": 4,
      "last_correct": true,
      "learning_progress": 0.0
    }
  },
  "source": "ep-4",
  "updated": 4
}
```

## Narration

- **t=1** (tick): I worked on goal-curiosity and committed True.
- **t=2** (tick): I worked on goal-safety and committed True.
- **t=3** (tick): I worked on goal-curiosity and committed True.
- **t=4** (tick): I worked on goal-safety and committed True.
