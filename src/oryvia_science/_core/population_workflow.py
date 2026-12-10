"""Alias: the association engine lives in oryvia_core.association (single shared copy)."""
import sys
from oryvia_core import association as _engine
sys.modules[__name__] = _engine
