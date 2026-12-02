"""Domain-specific exceptions for XRay Intelligence."""

from __future__ import annotations


class XRayIntelligenceError(Exception):
    """Base application exception."""


class InvalidInputFileError(XRayIntelligenceError):
    """Raised when an uploaded file fails format, size, or decoding validation."""


class OutOfScopeImageError(XRayIntelligenceError):
    """Raised when an image is outside supported adult frontal chest X-ray scope."""


class ReportExtractionError(XRayIntelligenceError):
    """Raised when a radiology report document cannot be parsed or decoded."""
