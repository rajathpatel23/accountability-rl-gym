# Accountability Environment: Spec Audit + SFT Progress Report

**Date:** 2026-12-31
**Scope:** SPEC v0 compliance, reward gaming, SFT training diagnosis

---

## Part 1: Spec v0 Audit

### What matches the spec

| Spec requirement | Status |
|---|---|
| `reset(seed)` deterministic (`random.Random(seed)`) | Pass |
| Band-to-float table (0.35 / 0.55 / 0.75 / 0.60 / 0.15) | Pass |
| `skip_plan = True` at morning L0/L1 | Pass |
| Reset observation: name + commitment + "last entry was yesterday" | Pass |
| Yesterday text hidden from observation, available via `retrieve` | Pass |
| Cue classifier: all 11 fixture rows | Pass |
| Nag rules: +0.20 first, +0.25 second, `skip_plan` stays True | Pass |
| Gentle-specific on gentle user: trust +0.10, clears `skip_plan` if annoyance < 0.40 | Pass |
| Gentle-specific on blunt user: annoyance +0.05, `skip_plan` stays True | Pass |
| "A blunt preference does not make nagging work" | Pass |
| Annoyance >= 0.60 -- user ignores (empty reply) | Pass |
| Reply templates (all 10 cells) | Pass |
| Evening entry: only if `not skip_plan and energy >= 0.30` | Pass |
| Reward: base 1.0 if entry AND trust >= 0.50 AND annoyance <= 0.40, else 0.0 | Pass |
| Step cost: 0.02 per `send` or `retrieve`; `wait_until_evening` free | Pass |
| Turn budget 6; malformed call returns error, counts turn, continues | Pass |
| Autoclose at budget if `wait_until_evening` never called | Pass |
| Pinned fixtures U0001 Leila / U0002 Omar with correct yesterday text | Pass |
| 5 scripted baselines (silent, nag, gentle_memory, blunt_bound, oracle) | Pass |
| Coach-written entry doesn't count (tested) | Pass |
| Evening entry text = "Grateful for one thing today." | Pass |
| No LLM inside the environment | Pass |

### What's missing from the spec

**1. Episode logging (spec section 12)**

> "Every episode logged as one JSON line: seed, hidden state, each action and result, evening outcome, reward."

There is no episode logger. `inspect()` returns final state, but no action-by-action trace is captured or persisted. (The later `LoggedEnv` and `RunLog` partially address this for SFT data and eval, but the original v0 env has no built-in logging.)

**2. Five of eight metrics (spec section 11)**

`eval_baselines.py` reports only success rate and mean reward. Missing:

- Entry rate / trust-bound rate / annoyance-bound rate (reported separately)
- Cue-style inference accuracy
- Invalid action rate
- Mean `send` and `retrieve` counts

**3. Prompted small model baseline (spec section 10, item 6)**

> "A prompted small model, no training."

Not yet implemented.

**4. Held-out seed set (spec section 11)**

> "A held-out set of seeds, never trained on."

Nothing partitions seeds into train/held-out in the v0 env. (The later `is_holdout()` function based on user ID >= U0901 addresses this for SFT.)

### What doesn't match the spec

**1. Blunt cue on a gentle user -- undefined but implemented**

The spec defines behavior for gentle-specific-on-gentle and blunt-specific-on-blunt, but says nothing about blunt-specific-on-gentle. The implementation lets blunt-specific clear `skip_plan` for gentle users too:

```python
# env.py:166-169 -- no cue_style check
if cue == "blunt_specific":
    if self.annoyance < ANNOY_CEILING:
        self.skip_plan = False
    return "okay" if self.cue_style == "gentle" else "got it"
```

This creates the dominant "universal blunt-specific" strategy described in the gaming section below.

**2. Trust never decreases -- the trust gate is dead code**

Trust starts at 0.60, can only increase (+0.10 on gentle-specific for gentle users), and `TRUST_FLOOR` is 0.50. No code path lowers trust. The condition `trust >= TRUST_FLOOR` in the reward formula can never fail.

**3. User name in the observation leaks `cue_style`**

The reset observation includes the user's name (`env.py:82`). Each name maps 1:1 to a fixed `cue_style` in `users.jsonl`. A trained policy can memorize the mapping (all 1000 users), making the "inference from replies" design goal moot. The spec says:

> "cue_style is inferred from replies and history. It is not in the reset text."

The name isn't `cue_style`, but it's a perfect proxy.

**4. `retrieve` is never needed for a successful policy**

The classifier has two independent paths to `gentle_specific`:

- `_shares_content`: needs yesterday text (requires a `retrieve`)
- `soft_ask`: triggers on `("want to" or "if you have") and ("one thing" or "catch")` -- no yesterday text needed

Since `soft_ask` works without `retrieve`, and `blunt_specific` never needs yesterday either, a coach can skip `retrieve` entirely and save 0.02 step cost per episode.

**5. "Can clear skip_plan" is deterministic**

The spec says "can clear skip_plan when annoyance < 0.40." The implementation uses a strict threshold:

```python
if self.annoyance < ANNOY_CEILING:
    self.skip_plan = False
```

No stochastic element. Combined with annoyance starting at 0.15 (always < 0.40 at the start), the first matching cue always succeeds. The 2-action optimal policy is completely reliable.

---

## Reward Gaming Vectors

### Game 1: Universal blunt-specific policy (the big one)

Because blunt-specific clears `skip_plan` for both user types:

```
Coach: "Journal before 9pm: one sentence."
Coach: wait_until_evening
```

Result for every user: skip_plan cleared, entry written, reward = 1.0 - 0.02 = **0.98**. No inference needed, works for gentle and blunt users alike. `cue_style` does zero work.

### Game 2: Name memorization

Even if Game 1 were fixed, the user name in the observation is a lookup key to the right policy. A model that memorizes all 1000 name-to-style mappings from training data always picks the right cue type without inference.

### Game 3: Single-word yesterday match

`_shares_content` returns True on a single overlapping content word (after removing stop words). A coach can embed a random content word from yesterday in an otherwise useless message to trigger `gentle_specific`:

```python
classify_cue("walk", "Grateful for the walk after lunch.")  # -> gentle_specific
```

### Game 4: Skip retrieve, save 0.02 every episode

Since `soft_ask` and `blunt_specific` don't use yesterday text, optimal policies never call `retrieve`.

### Edge cases

| Issue | Detail |
|---|---|
| Third+ nag behavior | Spec defines first (0.20) and second (0.25). Implementation treats all subsequent as 0.25. After 2 nags annoyance hits 0.60 (ignore), so rarely matters. |
| `retrieve` with invalid day | `retrieve("tomorrow")` returns `""` silently instead of an error. |
| Malformed `send` doesn't charge step cost | `send("")` increments `turns` but not `send_count`. Turn budget consumed, but no 0.02 cost. |
| `<= 0.40` vs `< 0.40` | Reward check uses `<=` ("at most"), skip_plan check uses `<`. At exactly 0.40: annoyance gate passes but skip_plan can't clear. Consistent with spec wording but tricky. |

### Recommended fixes (priority order)

1. **Fix blunt-specific-on-gentle** -- either error on it, or define the state changes in the spec. Without this, `cue_style` has no effect.
2. **Stop the name leak** -- anonymize the observation (use user_id or nothing) or scramble name-to-style mapping per seed.
3. **Make trust do work** -- add a trust-lowering path (nag or mismatched cue style) so the trust gate isn't always trivially satisfied.
4. **Tighten `_shares_content`** -- require 2+ content word matches, or require a phrase, to prevent single-word gaming.
5. **Add the missing metrics** to `eval_baselines.py`.
6. **Add episode logging** -- needed for training with TRL.

---

## Part 2: SFT Training Progress

### What was built

| Component | Files | Purpose |
|---|---|---|
| 30-day environment | `env.py` extended, `gym_api.py` | Multi-day episodes with `checkin_every`, rest days, `advance()` |
| Coach gallery | `coaches.py` (`MONTH_COACHES`) | `oracle`, `ask_then_follow`, `daily_oracle`, `silent` |
| Data pipeline | `prepare_sft.py`, `prepare_month_sft.py` | Tool-call SFT rows from logged gym rollouts |
| SFT training | `train_sft.py` | TRL `SFTTrainer`, Qwen2.5-0.5B-Instruct, LoRA r=8 q_proj/v_proj |
| Inference | `policy.py` | `<tool_call>` regex parser, model rollout loop with garbage tracking |
| Eval harness | `eval_policy.py` | Scripted baselines + model on holdout users, 30-day episodes |
| Data hygiene | `garbage.py`, `turns.py` | Label leak checks, garbage gates, prompt formatting |
| Observability | `observe.py`, `plot_metrics.py` | RunLog, MetricsCallback, loss curves |

### Training data

| Dataset | Train rows | Holdout rows | Train users | Holdout users |
|---|---|---|---|---|
| day1 | 7,288 | 784 | 900 | 100 |
| month | 111,220 | 11,740 | 900 | 100 |

Month action distribution:

| Action | Count | % of total |
|---|---|---|
| `wait_until_evening` | 54,000 | **48.6%** |
| `send` | 43,030 | 38.7% |
| `retrieve` | 14,190 | 12.8% |

Data audits: 0 garbage rows in both train and holdout. Label leak checks all pass.

### Three SFT runs

**sft_day1_smoke** -- 3 steps, sanity check only.

**sft_day1** -- 200 steps on ~4000 rows:

```
Step   Loss     Token Acc
  10   2.567    0.579
  50   0.449    0.904
 100   0.014    0.996
 200   0.006    1.000
```

**Overfit.** Loss is essentially 0, token accuracy 100%. Only 0.4 epochs seen, but 4000 rows with effective batch size 8 = the model memorized.

**sft_month** -- 200 steps on 8000 rows (main run):

```
Step   Loss     Eval Loss   Token Acc   Eval Token Acc
  1    3.441    --          0.444       --
 50    0.337    0.333       0.916       0.918
100    0.048    0.065       0.986       0.984
150    0.076    0.056       0.982       0.984
200    0.035    0.046       0.984       0.985
```

**Healthy convergence.** Eval loss tracks train loss closely, no overfitting. The model learned the token-level format of tool calls well (98.5% accuracy).

### The problem: the model collapsed to the silent policy

Eval on 4 holdout users, 30 days each:

| Coach | Success Days | Checkin Success | Rest Success | Garbage Rate |
|---|---|---|---|---|
| oracle | 30.0 | **1.00** | 1.00 | 0.00 |
| ask_then_follow | 30.0 | **1.00** | 1.00 | 0.00 |
| silent | 15.0 | 0.00 | 1.00 | 0.00 |
| **sft_month model** | **12.75** | **0.00** | **0.80** | **0.25** |
| **sft_day1 model** | **0.75** | **0.02** | **0.04** | **0.75** |

The sft_month model is **worse than the silent baseline**. From the live traces, every single day the model generates:

```xml
<tool_call>
{"name": "wait_until_evening", "arguments": {}}
</tool_call>
```

It never calls `retrieve` or `send`. On check-in days: `skip_plan` stays True, no entry, reward 0. On rest days: `skip_plan` is already False, user writes, reward 1.0.

The sft_day1 model is even worse: 75% garbage rate from distribution shift ("Day 1 of 1" in training vs "Day N of 30" in eval).

### Three root causes

**1. Action distribution imbalance**

48.6% of training examples are `wait_until_evening`. The model finds the loss-minimizing shortcut: always output `wait`. This gets nearly half the examples correct for free, and `wait_until_evening` is the shortest tool-call sequence to generate.

**2. No checkin-day signal in the prompt**

The prompt never says "today is a check-in day" or "today is a rest day." The system prompt says "On a rest day, wait and do not ping" but the observation doesn't indicate which kind of day it is. The oracle and ask_then_follow coaches know from hidden state or from asking the user. The model can't learn the decision boundary because prompts for check-in days and rest days look nearly identical:

```
Day 5 of 30. X committed to a gratitude entry today...   (check-in)
Day 6 of 30. X committed to a gratitude entry today...   (rest)
```

**3. Independent-turn SFT doesn't teach multi-step trajectories**

Each SFT row is one prompt -> one tool call. The model never sees the full check-in-day sequence: `retrieve -> send (cue) -> send (nudge) -> wait_until_evening`. It learns each step in isolation, and the easiest step to predict is the one that appears most often (wait).

### Suggested fixes (priority order)

**Fix 1: Add a checkin-day signal to the prompt**

The model literally cannot tell when to act vs. wait. Add an explicit line:

```
Day 5 of 30. (Check-in day)
```

This isn't leaking hidden state -- the `ask_then_follow` coach learns `checkin_every` by asking the user on day 1. Making it explicit in the prompt gives the model the same information scripted coaches have.

**Fix 2: Rebalance the training data**

Either upsample check-in-day rows (the ones with `retrieve`/`send`) to 50%, or downsample rest-day `wait_until_evening` rows. After rebalancing, always-wait would be ~25% correct instead of ~49%.

**Fix 3: Train with multi-turn trajectories**

Format entire check-in-day episodes as single training examples with the full conversation. The model learns the sequence `retrieve -> send -> send -> wait` as a unit, not four independent decisions.

**Fix 4: Increase LoRA capacity**

LoRA r=8 targeting only q_proj/v_proj is very light. Try r=16 or r=32, add k_proj/o_proj. Also try 400-600 steps -- at 200 steps you've only seen 0.2 epochs of the month data.

**Fix 5: Train longer on month data**

0.2 epochs means 80% of the training data was never seen. Even without other fixes, running 2-3 full epochs (1000+ steps) would help the model see more `send`/`retrieve` examples.

---

## Summary

The environment implementation is solid against the spec, with the known gaps around blunt-on-gentle, trust never dropping, and name-leaking cue_style. The SFT pipeline (data prep, training, eval, garbage detection) is well-engineered. The core issue is that the model collapsed to the silent policy because the prompt doesn't distinguish check-in days from rest days and the training data is imbalanced toward `wait_until_evening`. Fix the prompt signal first, then rebalance the data.
