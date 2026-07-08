"""
Standardized JSON response envelopes for integration endpoints.

All new integration/dashboard endpoints use these helpers so every
response shares the same predictable shape.

Success  →  {"success": true, "data": ...}
Error    →  {"success": false, "error": {"code": "...", "message": "...", "details": {...}}}
"""

from rest_framework.response import Response
from rest_framework import status as http_status


def success_response(data, status=http_status.HTTP_200_OK, **extra):
    """Wrap *data* in the standard success envelope."""
    body = {"success": True, "data": data}
    if extra:
        body.update(extra)
    return Response(body, status=status)


def error_response(code, message, details=None, status=http_status.HTTP_400_BAD_REQUEST):
    """Wrap an error in the standard error envelope.

    Parameters
    ----------
    code : str
        Machine-readable error code, e.g. ``"VALIDATION_ERROR"``.
    message : str
        Human-readable summary of what went wrong.
    details : dict | list | None
        Optional structured payload with field-level errors, etc.
    status : int
        HTTP status code (defaults to 400).
    """
    error_body = {"code": code, "message": message}
    if details is not None:
        error_body["details"] = details
    return Response({"success": False, "error": error_body}, status=status)
