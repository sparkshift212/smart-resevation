from django.db.models.signals import post_save
from django.dispatch import receiver
from django.forms.models import model_to_dict
from .models import Reservation
from .services.webhooks import dispatch_webhook
import logging

logger = logging.getLogger("integration")

@receiver(post_save, sender=Reservation)
def reservation_saved(sender, instance, created, **kwargs):
    """
    Listens for reservation saves and queues webhooks based on configuration.
    To avoid circular imports or recursion during massive syncs, we use 
    simple signal routing.
    """
    try:
        data = {
            'id': instance.id,
            'external_id': instance.external_id,
            'date': instance.date.isoformat(),
            'start_time': instance.start_time.isoformat() if instance.start_time else None,
            'party_size': instance.party_size,
            'status': instance.status,
            'table_label': instance.table.label if instance.table else None,
            'client_email': instance.client.email if instance.client else None,
            'client_name': f"{instance.client.first_name} {instance.client.last_name}" if instance.client else None,
        }

        if created:
            dispatch_webhook('reservation.created', data)
        else:
            if instance.status == 'cancelled':
                dispatch_webhook('reservation.cancelled', data)
            else:
                dispatch_webhook('reservation.updated', data)
                
    except Exception as e:
        logger.error(f"[SIGNALS] Error queuing webhook for reservation {instance.id}: {e}", exc_info=True)
