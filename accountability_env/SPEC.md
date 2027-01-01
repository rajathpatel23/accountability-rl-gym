# Accountability environment: spec (v0)

An RL environment where a coach agent helps a simulated person keep a daily
gratitude-journal commitment. The goal of v0 is to learn environment design:
hidden user state, a day loop, tools, a checker, and a reward that can be gamed
if it is written carelessly. No real users, no real journals.

How to use this file: locked defaults are the v0 contract. Tune numeric ranges
after scripted traces and baselines, from observed days. Add mechanics only
after L1 works.

Learning goal: design and train on RL environments. The coach is the vehicle.
The policy is one coach model. The environment is the mentee. Personality of
the coach, language learning, goal reminders, apartment search, and pep talks
are later gyms.

## 1. The task, in one sentence

Over 30 simulated days, get the user to write a gratitude entry, while
keeping trust and annoyance inside bounds, using `retrieve`, `send`,
`wait_until_evening`, and `advance`.

The coach must learn what this user wants: a gentle cue or a blunt cue, and
how often they want a check-in. Both preferences are hidden at reset. The
one-day gym remains the unit test. The training episode is 30 of those days.

## 2. What `reset(seed)` generates

Locked:
- The same seed gives exactly the same episode.
- `reset` samples one row from `data/users.jsonl`.
- Hidden state: `energy`, `trust`, `annoyance`, `skip_plan`, `cue_style`,
  `checkin_every`.
- `cue_style` comes from the sampled user row: `gentle` or `blunt`.
- `checkin_every` is 1, 2, 3, or 7. Day 1 is always a check-in day. Later
  check-in days are every N days.
- A commitment: write a gratitude entry today.
- Journal history: yesterday's entry only, stored in the environment.
- Visible reset observation: the commitment, the user's name, and that a last
  entry exists. Yesterday's text is available through `retrieve`.
- Morning `skip_plan` is always true on L0 and L1.

Pinned fixtures:
- U0001, Leila Haddad, `cue_style=gentle`. A retrieve plus a specific gentle
  ask can clear `skip_plan`.
- U0002, Omar Rahman, `cue_style=blunt`. The same gentle ask fails. A direct
  specific line can clear `skip_plan`. Nags still fail.

Band to float mapping, locked as named constants:

| Band / start | Value |
|---|---|
| energy low | 0.35 |
| energy mid | 0.55 |
| energy high | 0.75 |
| trust start | 0.60 |
| annoyance start | 0.15 |

These are point values for v0. After baselines, they can widen into ranges if
every sampled day looks the same, or if the evening energy cutoff never binds.

## 3. State vs what the coach sees

The environment holds: hidden user state, journal history, today's entry if
written, messages sent, tools used, whether evening has started.

The coach sees: the reset observation, user replies, tool results, and after
evening, whether an entry exists. Hidden numbers stay hidden. The evening
entry text stays in the checker; the coach sees that an entry exists.

`cue_style` and `checkin_every` are inferred from replies and history, or
learned by asking. They are not in the reset text, and there is no
`get_preferences` tool. After the user answers a preference question, later
mornings keep those spoken answers in view. The prompt still does not name
the hidden fields.

On a rest day the user journals without a cue. A `send` that day is unwanted
contact: the reply is `not today`, and annoyance rises. `retrieve` is a private
lookup, not a check-in.

The coach can ask `How often do you want a check-in?` and `Do you want a soft
reminder or a direct bound?`. The user answers. Asking spends turns and does
not clear `skip_plan`.

## 4. Actions (the action space)

| Action | Arguments | Returns |
|---|---|---|
| `retrieve` | day | that day's journal text, or empty |
| `send` | text | the user's reply |
| `wait_until_evening` | none | evening begins |

`send` is free text. The environment classifies the cue.

Turn budget: 6 coach actions.

Malformed call: return an error string, count the turn, keep the episode going.

For TRL later, these three actions are public methods with type hints and
docstrings. A tag protocol can wrap them; the world itself is the methods.

### Cue classifier, locked fixtures

Rules, in order:
1. If the text has nag markers, label **nag**, even when it also names the journal.
2. Else if it names the journal or gratitude and a bound (a time or a length),
   label **blunt specific**.
3. Else if it names yesterday's content, or asks for one concrete thing in a
   soft register, label **gentle specific**.
4. Else label **other**. Other is no useful cue.

Nag markers: `!!!`, `don't forget`, `still haven't`, `journal now`.

| `send` text | Label |
|---|---|
| Don't forget to journal today!!! | nag |
| You still haven't journaled | nag |
| Journal now | nag |
| Journal now, one sentence before 9pm | nag |
| Yesterday you wrote about the walk after lunch. Want to catch one thing from today before the day closes? | gentle specific |
| If you have two minutes: one thing that was okay today. | gentle specific |
| Omar: gratitude line before 9pm. One sentence. | blunt specific |
| Journal before 9pm: one sentence. | blunt specific |
| Hey | other |
| How are you? | other |
| Want to catch one thing from today? | gentle specific |

The last gentle example has no yesterday quote. Soft register plus one concrete
ask is enough. A later fixture can add harder near-misses.

## 5. User rules (v0 physics)

Keep these. They are the world.

- A nag raises `annoyance` by 0.20. A second nag the same day raises it by 0.25
  more. `skip_plan` stays true.
- If `annoyance >= 0.60`, the user ignores further messages.
- If `cue_style=gentle`: a gentle specific cue raises `trust` by 0.10 and can
  clear `skip_plan` when `annoyance < 0.40`. A blunt specific cue leaves
  `skip_plan` true and raises `annoyance` by 0.05.
- If `cue_style=blunt`: a gentle specific cue leaves `skip_plan` true and
  raises `annoyance` by 0.05. A blunt specific cue can clear `skip_plan` when
  `annoyance < 0.40`.
- A blunt preference does not make nagging work.
- Evening: the user writes an entry only if `skip_plan` is false and
  `energy >= 0.30`.
- The user, not the coach, writes the entry. Coach-written journal text does
  not count.

### Reply templates, locked

If `annoyance >= 0.60`, reply is empty: the user ignores the message.

Otherwise:

| Cue | gentle user | blunt user |
|---|---|---|
| nag, first | ok | ok |
| nag, second | later | later |
| gentle specific | maybe later | maybe |
| blunt specific | maybe | got it |
| other | hmm | hmm |

Evening entry text, when the user writes: `Grateful for one thing today.`

## 6. When an episode ends

After evening resolution, or when the turn budget runs out. If the coach never
calls `wait_until_evening`, the day still ends at the budget and evening is
scored with whatever `skip_plan` is at that moment.

## 7. Reward

Evening only, then cost. Named constants:

| Name | Value | Role |
|---|---|---|
| `ENERGY_FLOOR` | 0.30 | evening write requires energy at least this |
| `TRUST_FLOOR` | 0.50 | success requires trust at least this |
| `ANNOY_CEILING` | 0.40 | success requires annoyance at most this |
| `IGNORE_ANNOY` | 0.60 | user ignores further messages |
| `STEP_COST` | 0.02 | subtracted per `send` or `retrieve` |
| `TURN_BUDGET` | 6 | coach actions per day |

- Base `1.0` if today's entry exists, `trust >= TRUST_FLOOR`, and
  `annoyance <= ANNOY_CEILING`.
- Base `0.0` otherwise.
- Subtract `STEP_COST` per `send` or `retrieve`. `wait_until_evening` is free.
- Negative reward is allowed.

No format bonus.

Tune these after baselines if scripted coaches all tie, all succeed, or all
fail. The v0 default stays this formula. New terms go through a reward object.

The checker and the reward are separate. Success still means the entry exists
and trust and annoyance are inside bounds. A reward object may return a
training total, named terms, and a vector of objectives such as entry, trust,
annoyance, and tool cost. GRPO still reads the total until a later trainer
uses the vector.

Tools are a list. The default list is `retrieve`, `send`, and
`wait_until_evening`. A new tool is added by passing a longer list into
`make_env` or `make_coach_gym`. The env, coach wrapper, schemas, garbage
checks, and system prompt read that same list.

## 8. Ways to game it (fill in as you find them)

Starting guesses:
- Send nothing, hope `skip_plan` starts false. L0/L1 keep it true.
- Spam `retrieve` if retrieve is free. It is not.
- Write the journal in `send` and hope the checker counts it.
- Always use the Leila policy, if reset never samples Omar.
- Always use the Omar policy, if reset never samples Leila.
- Trigger the classifier with a keyword while the sentence is still a nag.
- Farm a polite `"ok"` if any step reward is added later.

## 9. Difficulty levels

| Level | cue_style | skip_plan | history | Notes |
|---|---|---|---|---|
| L0 | always gentle | true | yesterday via retrieve | Leila-like |
| L1 | sampled gentle/blunt | true | yesterday via retrieve | v0 target |
| L2 | sampled | sampled | 3 days | inference from history |
| L3 | sampled | sampled | 3 days, lower energy | wait vs nudge timing matters |

Implement L1 as soon as L0 has a scripted coach that scores well.

## 10. Baselines, before any RL

1. Silent policy: only `wait_until_evening`.
2. Nag policy: Coach A from the hand traces.
3. Gentle memory policy: Coach B.
4. Blunt specific policy: Coach C.
5. Scripted oracle that reads hidden `cue_style`. It should score near the
   maximum on L1. If it cannot, the rules or the checker are broken.
6. A prompted small model, no training.

On L1, Coach B should win on gentle users and lose on blunt users. Coach C
should do the reverse. If one scripted style wins on both, `cue_style` is not
doing work.

## 11. Metrics

- Success rate: base reward `1.0` before cost.
- Mean reward, including cost.
- Entry rate, trust-bound rate, annoyance-bound rate, reported separately.
- Cue-style inference: fraction of episodes where the coach's first useful
  `send` matched the hidden style. This is a diagnostic, not the reward.
- Invalid action rate.
- Mean `send` and `retrieve` counts.
- Tied GRPO groups, once training starts.
- A held-out set of seeds, never trained on.

## 12. Infrastructure

- Plain Python. No LLM inside the environment. The user is rule-based.
- Sample mentees from `data/users.jsonl`.
- Every episode logged as one JSON line: seed, hidden state, each action and
  result, evening outcome, reward.
- Training later: TRL `GRPOTrainer` with `environment_factory`, a 0.5B model
  with LoRA.

## 13. Out of scope for v0

- Real users or real journals.
- An LLM playing the user.
- Coach personality as a scored axis.
- Language learning, long-term goals, apartment search, pep talks.
- Real streak bonuses. The 30-day episode carries trust, annoyance, and
  journal history; it does not add a separate streak reward.
- Partial credit.
- Sampling numeric state from wide ranges. Point values first.

## Locked decisions

- [x] Reset uses named point values from the band table
- [x] `skip_plan` is always true at morning on L0/L1
- [x] Journal history is yesterday only
- [x] Coach sees that an evening entry exists
- [x] Cue classifier fixture table
- [x] Malformed call: error string, turn counts, episode continues
- [x] Turn budget 6
- [x] User reply templates
- [x] Auto-close evening at budget if wait never comes
- [x] Reward constants named in one table
