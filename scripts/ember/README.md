# Ember Clean Bronze lane

The supervisor runs on the local Linux user systemd manager. Workers use
`openrouter/meta/muse-ember-1.1:free` with OpenCode, up to four at a time.
The hourly timer culls workers with 35 minutes of log inactivity. Each worker
or job also has a 90-minute systemd limit. A separate ten-minute timer reaps
finished work and refills empty slots. Both timers share a queue lock. A
frontier slot holds a per-game reservation until its attempt exits.

## Start and inspect

```bash
python scripts/ember/schedule.py seed
python scripts/ember/schedule.py cutoff "$(date -d 'tomorrow 07:00' +%s)"
scripts/ember/install.sh
systemctl --user start ember.service
python scripts/ember/schedule.py status
systemctl --user list-timers ember.timer ember-fill.timer
journalctl --user -u ember.service -u ember-fill.service
```

The cutoff is an absolute local timestamp converted to epoch seconds. Set
`cutoff 0` only to pause all new launches. The existing timer continues to reap
and report. To begin another window, set its new cutoff and start
`ember.service`. An item can be started individually with
`scripts/ember/launch.sh GAME CARD` or requeued after a corrected failure with
`python scripts/ember/schedule.py retry GAME CARD`.

Game-owned card sources and approved jobs are in each game's `docs/ember/`.
`seed` snapshots new entries into the ignored `logs/ember/` queue. Enqueue a
reviewed, uniquely named card or job with
`python scripts/ember/schedule.py enqueue GAME PATH`. CPU jobs use shell
scripts supplied by the operator. Worker proposals in `NEXT.md` need review
before enqueueing.

## Execution and evidence

- Each card aims for 45–90 minutes of useful reasoning and bounded probing.
  Batch small reads into one card. Use an exact premise check under two
  minutes, a precise editable file list, and an objective game-owned audit.
- Scouts share a read-only checkout. Each frontier and job has a detached
  worktree. Game recordings are read-only inputs except the item's own
  `snes/<game>/recordings/ember/<name>/` output folder. Isolated worktrees
  contain copies of the selected game's ROM and save-state inputs.
- Use separate jobs for longer CPU runs. At most two jobs run together at nice
  15 and half a CPU core each. Each model worker is capped at 35% of one core.
  The scheduler pauses new work on high host load. The active OpenCode
  OpenRouter credential supplies a free-request quota check at launch.
- The queue records each transient service, exit status, attempt log, report,
  and job completion marker. A finished card without a report receives one
  same-session report recovery. Provider failures back off and restart.
  A killed job without an exit result gets one retry.
- A done card has a report. Its report can document red or blocked evidence.
  Review patches, re-run the exact acceptance check from the real
  predecessor, and replay from reset before promoting Clean progress. Avoid
  self-graded thresholds. Keep full transcripts and data tables in the
  card output, with the verdict and next dependency in `REPORT.md`.

ALTTP's second frontier waits for
`logs/ember/alttp/reviewed-a9-edge.json`. Chrono Trigger's recovery waits for
Gaspar's practice proof and patch. After review, use the owning game's
`docs/plan.md` or living residual for unresolved route work.
