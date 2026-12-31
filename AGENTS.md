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

# Format of the report

LaTeX in `report/`: `main.tex` holds the layout and imports one file per chapter from `chapters/`.

- **Length:** at most 4 pages, plus at most 4 pages of appendix. A4, PDF.
- **Layout:** two columns, 10 pt, 2 cm margins. Do not shrink fonts, margins or spacing to gain room; cut text instead.
- **Chapter titles** are specific to the project, not "Methods" or "Experiments".
- **Main text** only has the equations needed to follow it. Derivations and code go to the appendix.
- **Figures** are vector PDFs loaded from `results/figures/`, never copied. Three-panel figures span both
  columns (`figure*`); a figure for one column has to be drawn for that width. Text, lines and markers are readable in print.
- **Every figure** has axis labels, a title, a legend and a caption that can be understood alone: data and its size,
  method, settings, and whether it shows training, validation or test people. Define symbols and acronyms in it.
- **Required by the guidelines:** evidence that LMNN converges, and results on training people next to those on new people.
- **Citations:** BibTeX with `references.bib`. No Biber, it is broken on Jonas's Mac.
- **Build** from `report/`: `latexmk -pdf -outdir=build main`. It must stay buildable with LaTeX Workshop in VS Code.

# Reviewing the report

Read `STORYLINE.md` and `resources/guidelines/` first. Only flag problems, never rewrite.

- **Correct:** every number matches the final test results (`results/test_summary/`), or is marked
  as validation. Methods match the code. Theory matches `resources/papers/`.
- **Honest:** no claim goes beyond `STORYLINE.md`. Results and our explanations are kept apart.
- **Complete:** every method, assumption and design choice is explained and justified, in the
  main text or the appendix. The main text works without the appendix.
- **Understandable:** a classmate can follow it. Terms and symbols are explained before they are
  used and stay the same throughout.
- **Format:** it follows the rules above.
- **Human:** flag sentences that sound generic, inflated or machine-written.
- **Full draft:** also flag repetition, contradictions and missing transitions.

`resources/papers/Notes 2.pdf` is older than the project. It shows how we explain things, not what we did.
