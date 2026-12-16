"""PyInstaller entry point for the standalone scholarvoice executable."""

from scholarvoice.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
