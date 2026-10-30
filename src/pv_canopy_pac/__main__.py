"""Allow execution via `python -m pv_canopy_pac`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
