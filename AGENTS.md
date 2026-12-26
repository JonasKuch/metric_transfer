# Code style

This project values simplicity, elegance and readability, in both writing and
reviewing code.

- Choose the simplest design that fully solves the problem. Less code is
  better, unless it is harder to read.
- Write code that reads clearly top to bottom: precise names, small focused
  functions, early returns over deep nesting. Clear beats clever.
- Build only what is needed now. No speculative options, layers or
  abstractions. Prefer a little duplication to the wrong abstraction.
- Handle errors that can really happen. No defensive code for impossible cases.
- Comments explain why, not what. If code needs a "what" comment, rewrite it.
- Follow the patterns already in the codebase. Avoid new dependencies when a
  few clear lines will do.
- Remove dead code that your change leaves behind. Keep unrelated refactoring
  out of the change and suggest it separately.

Simplicity never justifies dropping correctness, security or data safety.

When reviewing, treat needless complexity and hard-to-read code as real
findings, and suggest the simpler version.