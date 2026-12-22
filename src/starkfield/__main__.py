"""``python -m starkfield``: the command line of :mod:`starkfield.cli`."""
import sys

from .cli import main

if __name__ == "__main__":                                  # worker processes import this file
    sys.exit(main())
