"""Domain exceptions raised by PeakSig application services."""


class PeakSigError(Exception):
    """Base class for errors safe to present to an application user."""


class ConfigurationError(PeakSigError):
    """A configured executable or data file is unavailable."""


class InputValidationError(PeakSigError):
    """A supplied genomic input is malformed or exceeds configured limits."""


class EngineExecutionError(PeakSigError):
    """The external PeakSig process failed or timed out."""


class OutputSchemaError(PeakSigError):
    """The external process returned incomplete or malformed output."""
