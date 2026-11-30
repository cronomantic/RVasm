"""Allow ``python -m rvassembler``."""

import sys

from .cli import main

sys.exit(main())
