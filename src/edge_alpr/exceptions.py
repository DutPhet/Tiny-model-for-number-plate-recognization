"""Domain exceptions shared by configuration, artifact and runtime loading."""

from __future__ import annotations


class ConfigError(ValueError):
    """Invalid, incomplete or unsupported ALPR configuration."""


class ContractMismatchError(RuntimeError):
    """A model artifact, sidecar or runtime tensor violates the v3 contract."""
