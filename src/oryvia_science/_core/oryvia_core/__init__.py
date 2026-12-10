"""Shared scientific core for ORYVIA Workstation and GenoEffects.

The core has no HTTP, browser or command-line dependencies. Both products call
the same functions, so identical inputs and settings give identical outputs.
"""

CORE_VERSION = '0.4.20'   # bumped when numbers, defaults or run behaviour change (see scripts/core_fingerprints.json)
RUN_SCHEMA = 'oryvia.run.v1'
