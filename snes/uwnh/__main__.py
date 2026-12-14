"""CLI entrypoint for ``python -m uwnh`` / ``python -m snes.uwnh``."""

from __future__ import annotations

from .uwnh_bot import main

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
