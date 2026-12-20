"""NES movies (TASVideos and others) as references for our own NES work.

```bash
uv run python -m retro_harness.nes_tas list
uv run python -m retro_harness.nes_tas fetch                 # pinned mirrors -> nes/<game>/tas/ref/
uv run python -m retro_harness.nes_tas check tmnt_ii         # FCEUX match, stable-retro match, contact sheet
uv run python -m retro_harness.nes_tas export tmnt_ii        # a save state at every stage
uv run python -m retro_harness.nes_tas import ~/Downloads/x.fm2 --game kirby_adventure
```

* :mod:`.movie`: read fm2, bk2, fcm; write fm2, bk2
* :mod:`.replay`: play a movie on our core, exactly or re-timed for stable-retro; save states
* :mod:`.reference`: the same movie in FCEUX, headless, as the outside check
* :mod:`.catalog`: ``tapes.json``, download, import

Movies, and states or tapes made from them, are references. They are not runs of ours.
"""

from retro_harness.nes_tas.movie import NesMovie, parse_movie, write_movie

__all__ = ["NesMovie", "parse_movie", "write_movie"]
