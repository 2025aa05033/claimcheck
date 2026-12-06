"""`python -m claimcheck.cli` entry point (the CLI lives in claimcheck.interface.cli)."""

from claimcheck.interface.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
