"""Source adapters. Every adapter is isolated and reports its own status."""

from .base import SourceAdapter, SourceHTTPError, http_get_json, http_get_text, http_request

__all__ = ["SourceAdapter", "SourceHTTPError", "http_get_json", "http_get_text", "http_request"]
