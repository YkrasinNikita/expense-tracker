"""Legacy-friendly entry point: ``python cli.py``."""

from src.cli import main

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
