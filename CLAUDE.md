@AGENTS.md

# Stay on the storyline

`STORYLINE.md` defines the question, the main comparison and what is only an outlook.

- Read it before planning, making figures or writing text.
- Say in every plan which part of it the work serves.
- The highest number is not automatically the main message. If results pull away from the
  storyline, or another file contradicts it, ask me before changing the focus.
- If results change a number or claim in it, update it in the same change.

## Writing the report
1. First an outline: one message per paragraph, with its storyline row and its figure or
   number. Write no text before I approve it.
2. Take every number from the saved results (`results/`), not from older notes. Final claims
   use the test results.
3. Keep measured results and our explanations apart, as in `STORYLINE.md`.
4. Give `STORYLINE.md`, the approved outline and these rules to every agent that writes or reviews.
5. Afterwards, a separate reviewer checks only two things: does each paragraph serve the
   storyline, and is each claim backed by a result or a source?

# Git

Commit or push only when I specifically ask for it. Never add a Claude signature
or co-author line.

# Second opinions from Codex

Use the Codex CLI as an independent reviewer of plans and code.

**Non-trivial** means the change touches more than 3 files, changes behavior,
or involves a design decision. Skip Codex for small changes, docs, formatting
and config tweaks, unless I ask for it.

## Rules for every Codex run
- Codex can take several minutes. Use a 10-minute timeout or run it in the
  background, and wait for the result before continuing.
- Codex only reviews. You make the edits.
- Check each point against the code before acting on it. Codex can be wrong.
- Prefer the simplest fix. If a suggestion adds more complexity than the problem
  justifies, reject it and say so.
- If Codex fails or hits a usage limit, tell me and carry on without it.
  Never claim a review happened if it didn't.

## Plan review
Before presenting a non-trivial plan for approval, get Codex's critique:

```bash
codex exec --sandbox read-only - <<'EOF'
Critique this plan against the codebase. Look for wrong assumptions,
missing steps and risks. Say what could be simpler or left out.
Also check that it serves the question and main comparison in STORYLINE.md.
Do not edit anything.

<full plan here>
EOF
```

To discuss its points, continue the same session with the session ID it printed:

```bash
codex exec resume <SESSION_ID> - <<'EOF'
<your response>
EOF
```

- Max 3 rounds. Stop early once there are no substantial objections.
- Present the final plan with what you accepted, what you rejected, and why.

## Code review
After finishing a non-trivial change, once tests pass, reread your diff and
simplify what you can. Then, before telling me it's done, run the one that fits:

```bash
codex review --uncommitted   # work not committed yet
codex review --base main     # work committed on a branch
```

For risky changes (auth, payments, migrations, concurrency, data deletion),
also run:

```bash
codex exec --sandbox read-only - <<'EOF'
Do an adversarial review of the current changes: uncommitted work, including
untracked files, or this branch compared to main if everything is committed.
Challenge the approach, assumptions and tradeoffs, and look for ways this
fails in production. Do not edit anything.
EOF
```

- Fix the valid findings and rerun the tests.
- Do one follow-up review at most, and only if the fixes were substantial.
- Tell me what Codex found, what you fixed, and what you rejected and why.