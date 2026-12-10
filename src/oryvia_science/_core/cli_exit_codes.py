"""Separate command usage errors from retained partial scientific results."""
from __future__ import annotations

import argparse
import sys

EXIT_COMPLETE = 0
EXIT_FAILURE = 1
EXIT_PARTIAL = 2
EXIT_USAGE = 64  # EX_USAGE; portable numeric convention, including Windows.


class UsageArgumentParser(argparse.ArgumentParser):
    """Keep argparse help at zero; malformed invocations use EX_USAGE."""

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f'{self.prog}: error: {message}\n')
