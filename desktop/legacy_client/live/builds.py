"""Explicit desktop builds with reviewed card mappings and a shared layout."""

SUPPORTED_BUILDS = ("37.2.0.258741", "37.2.2.260263", "37.2.2.260747")
LOG_BUILDS = tuple(version.rsplit(".", 1)[1] for version in SUPPORTED_BUILDS)
