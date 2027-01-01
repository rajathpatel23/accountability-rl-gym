Synthetic gym data.

- `users.jsonl`: 1000 mentees. Hidden fields such as `cue_style` stay in this
  file and in `inspect()`. They do not belong in the coach prompt.
- `coaches.jsonl`: scripted coach personas used while building the gym.
- `gratitude_habit_coach.jsonl`: Adaption rows kept as source material.
  Filter before SFT. Do not overwrite this file.

Generated turn logs and SFT files are rebuilt locally. They are not stored in
git.
