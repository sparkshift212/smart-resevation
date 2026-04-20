"""
Auto-table-assignment service for Smart Reserve.

When an external reservation arrives **without** a table reference, this
module finds the *smallest* available table that can seat the requested
party size at the given date + time slot.

'Available' means:
  - ``Table.status == 'available'``     (not deactivated / inactive)
  - No active reservation (pending/confirmed/seated) at the same
    ``(table, date, start_time)`` combination.
"""

import logging

from reservations.models import Table, Reservation

logger = logging.getLogger("integration")


def auto_assign_table(date, start_time, party_size, exclude_reservation_pk=None):
    """Find the smallest available table that fits *party_size*.

    Parameters
    ----------
    date : datetime.date
    start_time : datetime.time
    party_size : int
    exclude_reservation_pk : int | None
        If this is an *upsert*, exclude the existing reservation's table
        from the conflict check so the same table can be reused.

    Returns
    -------
    Table | None
        The best-fit ``Table`` instance, or ``None`` if nothing is
        available (caller should return a structured error).
    """
    # Tables already booked at this slot
    conflict_qs = Reservation.objects.filter(
        date=date,
        start_time=start_time,
        status__in=["pending", "confirmed", "seated"],
    )
    if exclude_reservation_pk:
        conflict_qs = conflict_qs.exclude(pk=exclude_reservation_pk)

    booked_table_ids = set(conflict_qs.values_list("table_id", flat=True))

    # Find the smallest table ≥ party_size that's not booked
    candidate = (
        Table.objects.filter(
            status=Table.Status.AVAILABLE,
            seats__gte=party_size,
        )
        .exclude(id__in=booked_table_ids)
        .order_by("seats", "label")
        .first()
    )

    if candidate:
        logger.info(
            "integration.table_assignment.success",
            extra={
                "table_id": candidate.id,
                "table_label": candidate.label,
                "seats": candidate.seats,
                "party_size": party_size,
                "date": str(date),
                "start_time": str(start_time),
            },
        )
    else:
        logger.warning(
            "integration.table_assignment.no_availability",
            extra={
                "party_size": party_size,
                "date": str(date),
                "start_time": str(start_time),
            },
        )

    return candidate
