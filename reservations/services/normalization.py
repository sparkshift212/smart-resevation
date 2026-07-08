"""
Payload normalization service for Smart Reserve integrations.

Both manual UI creation and external ingest channel through this module
so that the internal Reservation shape is always consistent regardless
of the input source.

Responsibilities
-----------------
* Split a combined ``customer_name`` into ``first_name`` / ``last_name``.
* Map external ``datetime`` strings to separate ``date`` + ``start_time``.
* Translate provider status strings to internal ``Reservation.Status``.
* Validate required fields and return structured errors.
"""

import logging
from datetime import datetime, date, time

from django.utils import timezone

from reservations.models import Reservation

logger = logging.getLogger("integration")

# ── Status mapping ────────────────────────────────────────────────────────────
# Maps common external status strings to our internal Status enum values.
# Case-insensitive matching is applied at lookup time.
_EXTERNAL_STATUS_MAP = {
    # Direct matches
    "pending": Reservation.Status.PENDING,
    "confirmed": Reservation.Status.CONFIRMED,
    "seated": Reservation.Status.SEATED,
    "completed": Reservation.Status.COMPLETED,
    "cancelled": Reservation.Status.CANCELLED,
    "canceled": Reservation.Status.CANCELLED,  # US spelling
    "no_show": Reservation.Status.NO_SHOW,
    "noshow": Reservation.Status.NO_SHOW,
    "no-show": Reservation.Status.NO_SHOW,
    # Common provider aliases
    "active": Reservation.Status.CONFIRMED,
    "approved": Reservation.Status.CONFIRMED,
    "checked_in": Reservation.Status.SEATED,
    "arrived": Reservation.Status.SEATED,
    "done": Reservation.Status.COMPLETED,
    "finished": Reservation.Status.COMPLETED,
}


def map_status(external_status: str) -> str | None:
    """Map *external_status* to an internal ``Reservation.Status`` value.

    Returns ``None`` if the status is unrecognised — callers should reject
    the payload with a structured 4xx response rather than guessing.
    """
    if not external_status:
        return None
    return _EXTERNAL_STATUS_MAP.get(external_status.strip().lower())


def split_customer_name(full_name: str) -> tuple[str, str]:
    """Split a combined name into ``(first_name, last_name)``.

    Rules:
    * Single word → first_name only, last_name defaults to ``"-"``.
    * Two words → first / last.
    * Three+ words → first word is first_name, rest is last_name.
    """
    parts = full_name.strip().split()
    if not parts:
        return ("Guest", "-")
    if len(parts) == 1:
        return (parts[0], "-")
    return (parts[0], " ".join(parts[1:]))


def parse_datetime_fields(payload: dict) -> tuple[date | None, time | None]:
    """Extract ``date`` and ``start_time`` from *payload*.

    Accepts several input shapes:
    * ``{"date": "2025-12-25", "time": "19:00"}`` — separate fields
    * ``{"datetime": "2025-12-25T19:00:00"}`` — combined ISO datetime
    * ``{"date": "2025-12-25", "start_time": "19:00"}`` — internal naming
    """
    parsed_date = None
    parsed_time = None

    # 1. Try combined datetime first
    combined = payload.get("datetime")
    if combined:
        try:
            dt = datetime.fromisoformat(str(combined))
            parsed_date = dt.date()
            parsed_time = dt.time()
            return parsed_date, parsed_time
        except (ValueError, TypeError):
            pass

    # 2. Separate date field
    raw_date = payload.get("date")
    if raw_date:
        try:
            if isinstance(raw_date, date):
                parsed_date = raw_date
            else:
                raw_date_str = str(raw_date).strip()
                parsed_date = datetime.strptime(raw_date_str, "%Y-%m-%d").date()
        except (ValueError, TypeError):
            # Accept common WordPress/form plugin formats.
            raw_date_str = str(raw_date).strip() if raw_date else ""
            for fmt in ("%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%m-%d-%Y"):
                try:
                    parsed_date = datetime.strptime(raw_date_str, fmt).date()
                    break
                except (ValueError, TypeError):
                    continue

    # 3. Time field — accept "time" or "start_time"
    raw_time = payload.get("time") or payload.get("start_time")
    if raw_time:
        try:
            if isinstance(raw_time, time):
                parsed_time = raw_time
            else:
                parsed_time = datetime.strptime(str(raw_time), "%H:%M").time()
        except (ValueError, TypeError):
            # Try with seconds
            try:
                parsed_time = datetime.strptime(str(raw_time), "%H:%M:%S").time()
            except (ValueError, TypeError):
                # Accept 12-hour input like "7:30 PM" from web forms.
                try:
                    parsed_time = datetime.strptime(str(raw_time).strip(), "%I:%M %p").time()
                except (ValueError, TypeError):
                    try:
                        parsed_time = datetime.strptime(str(raw_time).strip(), "%I:%M%p").time()
                    except (ValueError, TypeError):
                        pass

    return parsed_date, parsed_time


class NormalizationResult:
    """Container for the outcome of ``normalize_ingest_payload``."""

    __slots__ = ("is_valid", "data", "errors")

    def __init__(self, *, data=None, errors=None):
        self.data = data or {}
        self.errors = errors or {}
        self.is_valid = not self.errors


def normalize_ingest_payload(payload: dict) -> NormalizationResult:
    """Normalize an external provider payload to internal Reservation shape.

    Returns a ``NormalizationResult`` with either ``.data`` (success) or
    ``.errors`` (structured dict of field-level issues).

    Expected input keys (all optional except customer_name + date/time + guests):
        customer_name | first_name + last_name
        date + time | datetime
        guests | party_size
        status
        external_id
        special_requests
        table_id  (optional — triggers auto-assignment if absent)
        email
        phone
    """
    errors: dict[str, str] = {}

    # ── Customer name ─────────────────────────────────────────────────────────
    first_name = payload.get("first_name", "").strip()
    last_name = payload.get("last_name", "").strip()
    customer_name = (payload.get("customer_name") or payload.get("name") or "").strip()

    if first_name and last_name:
        pass  # already split
    elif customer_name:
        first_name, last_name = split_customer_name(customer_name)
    elif first_name:
        last_name = last_name or "-"
    else:
        errors["customer_name"] = "Customer name is required (provide customer_name or first_name + last_name)."

    # ── Date and time ─────────────────────────────────────────────────────────
    parsed_date, parsed_time = parse_datetime_fields(payload)

    if parsed_date is None:
        errors["date"] = "A valid date is required (YYYY-MM-DD or ISO datetime)."
    elif parsed_date < timezone.now().date():
        errors["date"] = "Reservation date cannot be in the past."

    if parsed_time is None:
        errors["time"] = "A valid time is required (HH:MM or ISO datetime)."

    # ── Party size / guests ───────────────────────────────────────────────────
    party_size = payload.get("party_size") or payload.get("guests")
    if party_size is not None:
        try:
            party_size = int(party_size)
            if party_size < 1:
                errors["party_size"] = "Party size must be at least 1."
        except (ValueError, TypeError):
            errors["party_size"] = "Party size must be a positive integer."
    else:
        errors["party_size"] = "Party size / guests count is required."

    # ── Status ────────────────────────────────────────────────────────────────
    raw_status = payload.get("status", "pending")
    internal_status = map_status(raw_status)
    if internal_status is None:
        valid_choices = sorted(set(_EXTERNAL_STATUS_MAP.keys()))
        errors["status"] = (
            f"Unknown status '{raw_status}'. "
            f"Supported values: {', '.join(valid_choices)}."
        )

    # ── External ID ───────────────────────────────────────────────────────────
    external_id = str(payload.get("external_id", "")).strip()

    # ── Optional fields ───────────────────────────────────────────────────────
    email = payload.get("email", "").strip()
    phone = payload.get("phone", "").strip()
    special_requests = payload.get("special_requests", "").strip()
    table_id = payload.get("table_id")

    if errors:
        logger.info(
            "integration.normalization.failed",
            extra={"errors": errors, "external_id": external_id},
        )
        return NormalizationResult(errors=errors)

    data = {
        "first_name": first_name,
        "last_name": last_name,
        "email": email,
        "phone": phone,
        "date": parsed_date,
        "start_time": parsed_time,
        "party_size": party_size,
        "status": internal_status,
        "external_id": external_id,
        "special_requests": special_requests,
        "total_price": float(payload.get("total_price", 0.00)),
        "table_id": int(table_id) if table_id else None,
    }

    logger.info(
        "integration.normalization.success",
        extra={
            "external_id": external_id,
            "date": str(parsed_date),
            "party_size": party_size,
            "status": internal_status,
        },
    )
    return NormalizationResult(data=data)
