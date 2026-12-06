"""Public inference namespace for model artifact contracts.

The implementation lives in :mod:`edge_alpr.contracts` for backwards
compatibility with existing callers; this module exposes the same API from the
inference package specified by the v3 architecture.
"""

from edge_alpr.contracts import (
    ModelMeta,
    load_model_meta,
    sha256_file,
    validate_layout_activation,
    validate_model_contract,
    verify_manifest_sha256,
)
from edge_alpr.exceptions import ContractMismatchError

__all__ = [
    "ContractMismatchError",
    "ModelMeta",
    "load_model_meta",
    "sha256_file",
    "validate_layout_activation",
    "validate_model_contract",
    "verify_manifest_sha256",
]
