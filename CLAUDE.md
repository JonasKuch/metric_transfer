@AGENTS.md

# Stay on the storyline

`STORYLINE.md` defines the question, the main comparison and what is only an outlook.

- Read it before planning, making figures or writing text.
- Say in every plan which part of it the work serves.
- The highest number is not automatically the main message. If results pull away from the
  storyline, or another file contradicts it, ask me before changing the focus.
- If results change a number or claim in it, update it in the same change.

## Writing the report
Priority 1: it reads as written by a human. Use `resources/papers/Notes 2.pdf` as the model for how I explain things.

1. **Outline:** draft it, have Codex review it and fix the valid points. Then propose it in the chat,
   with what you rejected and why. Adapt it to my comments, and wait for my approval. Ask Codex again
   only if my comments change it a lot.
2. **Content:** draft the content of the whole section: for each paragraph the message, points, evidence and
   what to leave out. Have Codex check it once against "Reviewing the report" in `AGENTS.md`, above all for
   correctness, understandability and gaps, and fix the valid points. Then propose 2 to 4 paragraphs at a time
   in the chat, with what you rejected and why. Adapt until I say "go". Write nothing into the report before
   that. Ask Codex again only if my comments change the content a lot.
3. **Each finished section** gets two separate Codex runs: a review, and a reading as an outsider (below).
   Check their points, then bring me the ones that matter.
4. **At the end:** the same two runs on the full draft.
   You rewrite it once into one fluent text, Codex checks all numbers and claims again, and I read and adapt it.

**Order of writing**, one chat per step (sections as in the outline):
1. Section 1, the introduction: it sets the question and the terms that all other sections follow
2. Section 2, the methods
3. Section 3, the test setup
4. Section 4, the results, with figures 3 and 4 redrawn for one column
5. Section 5, the conclusion. It answers the question of the introduction; adjust the introduction if they do not match
6. Appendix
7. Full draft: "At the end" above

Start each chat by reading the outline and the finished chapters. If something decided there affects later
sections, add it to the outline.

Give `STORYLINE.md` and the approved outline (`plans/report_outline.md`) to every agent that writes or
reviews, except the outsider.

**The outsider** gets only the PDF built so far, copied into an empty folder outside the repo, in a new
session every time. It plays a classmate who knows the course but not the project or code, and lists what is
unclear, undefined or missing to follow and repeat the work. Tell it which sections are not written yet, so
that it does not report them as missing. Answer its points in the report, not in the chat.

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