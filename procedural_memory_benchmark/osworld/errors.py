"""OSWorld integration error types."""


class OSWorldError(Exception):
    """Base class for OSWorld integration errors."""


class OSWorldPathError(OSWorldError):
    """Raised when an OSWorld repository or artifact path is invalid."""


class OSWorldMetadataError(OSWorldError):
    """Raised when OSWorld metadata files cannot be loaded or normalized."""


class OSWorldAnnotationError(OSWorldError):
    """Raised when user-supplied OSWorld annotations are missing or invalid."""


class OSWorldTrajectoryError(OSWorldError):
    """Raised when local OSWorld trajectory artifacts cannot be imported."""


class OSWorldPublicDatasetError(OSWorldError):
    """Raised when public OSWorld trajectory archives cannot be inspected."""


class OSWorldLLMAnalysisError(OSWorldError):
    """Raised when optional LLM-assisted OSWorld analysis fails."""
