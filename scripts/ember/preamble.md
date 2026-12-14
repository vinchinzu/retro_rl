# Ember Clean Bronze worker

Work on the attached card in this isolated checkout. The game preamble below
supplies local conventions. Execute its premise check first. If a required
artifact or baseline fails, record the exact failure and stop.

- Use the exact edit list. Read local docs and the minimal source your card
  names. Keep route changes in that game's Composer. Never write RAM, edit an
  existing save state, run git writes, access credentials, or send files to
  external services. Use `git diff` to export a candidate for review.
- Use `$EMBER_OUTPUT` for every work product. `$EMBER_BASE` exposes selected
  read-only game recordings. Headless SDL/Qt and UV_NO_SYNC are set for you.
- Submit evidence as you go. Put full tables, an annotated controller draft,
  command transcripts, and rejected hypotheses in separate files when the card
  asks for them. Prefer specific, actionable artifacts over repeated prose.
- Keep local commands bounded. At most one emulator process at a time and no
  emulator or polling loops in the background. For a long run, draft the exact
  command and expected predicate in `NEXT.md` for the scheduled job queue.
- Write a nonempty `$EMBER_OUTPUT/REPORT.md` early and update it before closing.
  Keep the final report under 80 lines. Include provenance, exact verification
  command, exit status, evidence paths, and the next unresolved dependency.
  A blocked or red result is a valid report. A Clean claim requires the
  card's independent pass check using the actual predecessor.
