"""
Idempotent upsert service for Smart Reserve integrations.

When an external system sends a reservation, we key it on
``(integration_source, external_id)`` and either *create* a new record
or *update* the existing one — never producing duplicates.

This module also orchestrates client get-or-create and auto-table
assignment, combining all service layers into a single transactional
operation.
"""

import logging

from django.db import transaction

from reservations.models import Client, Reservation, Table
from reservations.services.table_assignment import auto_assign_table
from reservations.services.response import error_response

logger = logging.getLogger("integration")


class UpsertResult:
    """Container returned by ``upsert_reservation``."""

    __slots__ = ("reservation", "created", "error_response")

    def __init__(self, *, reservation=None, created=False, error_response=None):
        self.reservation = reservation
        self.created = created
        self.error_response = error_response

    @property
    def ok(self):
        return self.error_response is None


def upsert_reservation(normalized_data: dict, integration_source) -> UpsertResult:
    """Create or update a reservation from the normalized payload.

    Parameters
    ----------
    normalized_data : dict
        Output of ``normalize_ingest_payload().data``.
    integration_source : IntegrationSource
        The authenticated integration source (from auth backend).

    Returns
    -------
    UpsertResult
        ``result.ok`` is ``True`` on success, ``False`` if an error
        response should be returned to the caller.
    """
    ext_id = normalized_data["external_id"] or None

    with transaction.atomic():
        # ── 1. Resolve or create the Client ───────────────────────────────
        email = normalized_data.get("email")
        first_name = normalized_data["first_name"]
        last_name = normalized_data["last_name"]
        phone = normalized_data.get("phone", "")

        if email:
            client, _created = Client.objects.get_or_create(
                email=email,
                defaults={
                    "first_name": first_name,
                    "last_name": last_name,
                    "phone": phone,
                },
            )
            # Update name/phone if client already existed
            if not _created:
                changed = False
                if client.first_name != first_name:
                    client.first_name = first_name
                    changed = True
                if client.last_name != last_name:
                    client.last_name = last_name
                    changed = True
                if phone and client.phone != phone:
                    client.phone = phone
                    changed = True
                if changed:
                    client.save()
        else:
            # No email — generate a placeholder so unique constraint holds.
            placeholder_email = (
                f"{first_name.lower()}.{last_name.lower()}"
                f"@{integration_source.name.lower().replace(' ', '-')}.integration"
            )
            client, _created = Client.objects.get_or_create(
                email=placeholder_email,
                defaults={
                    "first_name": first_name,
                    "last_name": last_name,
                    "phone": phone,
                },
            )

        # ── 2. Resolve the Table ──────────────────────────────────────────
        table_id = normalized_data.get("table_id")
        existing_reservation = None

        # Check if this is an upsert (existing record)
        if ext_id:
            existing_reservation = Reservation.objects.filter(
                integration_source=integration_source,
                external_id=ext_id,
            ).first()

        table = None
        if table_id:
            try:
                table = Table.objects.get(pk=table_id)
            except Table.DoesNotExist:
                return UpsertResult(
                    error_response=error_response(
                        code="TABLE_NOT_FOUND",
                        message=f"Table with id {table_id} does not exist.",
                        status=400,
                    )
                )
            # Validate capacity
            if normalized_data["party_size"] > table.seats:
                return UpsertResult(
                    error_response=error_response(
                        code="OVER_CAPACITY",
                        message=(
                            f"Party size ({normalized_data['party_size']}) exceeds "
                            f"table capacity ({table.seats} seats)."
                        ),
                        status=400,
                    )
                )
        else:
            # Auto-assign table
            exclude_pk = existing_reservation.pk if existing_reservation else None
            table = auto_assign_table(
                date=normalized_data["date"],
                start_time=normalized_data["start_time"],
                party_size=normalized_data["party_size"],
                exclude_reservation_pk=exclude_pk,
            )
            if table is None:
                return UpsertResult(
                    error_response=error_response(
                        code="NO_AVAILABILITY",
                        message=(
                            f"No table available for {normalized_data['party_size']} guests "
                            f"on {normalized_data['date']} at {normalized_data['start_time']}."
                        ),
                        status=409,
                    )
                )

        # ── 3. Check slot conflict (if specifying a table explicitly) ─────
        if table_id:
            conflict_qs = Reservation.objects.filter(
                table=table,
                date=normalized_data["date"],
                start_time=normalized_data["start_time"],
                status__in=["pending", "confirmed", "seated"],
            )
            if existing_reservation:
                conflict_qs = conflict_qs.exclude(pk=existing_reservation.pk)
            if conflict_qs.exists():
                return UpsertResult(
                    error_response=error_response(
                        code="SLOT_CONFLICT",
                        message=(
                            f"Table '{table.label}' is already booked for "
                            f"{normalized_data['date']} at {normalized_data['start_time']}."
                        ),
                        status=409,
                    )
                )

        # ── 4. Create or Update ───────────────────────────────────────────
        reservation_fields = {
            "client": client,
            "table": table,
            "date": normalized_data["date"],
            "start_time": normalized_data["start_time"],
            "party_size": normalized_data["party_size"],
            "status": normalized_data["status"],
            "source": "api",
            "special_requests": normalized_data.get("special_requests", ""),
            "total_price": normalized_data.get("total_price", 0.00),
            "integration_source": integration_source,
        }

        if existing_reservation:
            # UPDATE existing
            for field, value in reservation_fields.items():
                setattr(existing_reservation, field, value)
            existing_reservation.save()
            logger.info(
                "integration.upsert.updated",
                extra={
                    "reservation_id": existing_reservation.id,
                    "external_id": ext_id,
                    "source": integration_source.name,
                },
            )
            return UpsertResult(reservation=existing_reservation, created=False)
        else:
            # CREATE new
            reservation = Reservation.objects.create(
                external_id=ext_id,
                **reservation_fields,
            )
            logger.info(
                "integration.upsert.created",
                extra={
                    "reservation_id": reservation.id,
                    "external_id": ext_id,
                    "source": integration_source.name,
                },
            )
            return UpsertResult(reservation=reservation, created=True)
