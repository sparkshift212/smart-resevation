import json
import time
import hmac
import hashlib
import logging
import requests
from datetime import timedelta
from django.utils import timezone
from reservations.models_sync import WebsiteSyncConfig, WebhookDelivery

logger = logging.getLogger("integration")

MAX_RETRIES = 5
RETRY_BACKOFF_BASE_MINUTES = 5

def sign_payload(payload: str, secret: str) -> str:
    """Securely sign payload using HMAC-SHA256."""
    return hmac.new(
        secret.encode('utf-8'),
        payload.encode('utf-8'),
        hashlib.sha256
    ).hexdigest()

def dispatch_webhook(event_type: str, data: dict, config: WebsiteSyncConfig = None):
    """
    Constructs and attempts to deliver a webhook synchronously.
    If it fails, it is queued for retry by the management command.
    """
    if config is None:
        config = WebsiteSyncConfig.get_singleton()

    if not config.webhook_url:
        return  # Nothing to do if no webhook is configured

    # Check triggers
    if event_type == 'reservation.created' and not config.trigger_new_reservation:
        return
    if event_type == 'reservation.cancelled' and not config.trigger_cancellation:
        return

    payload = {
        'event': event_type,
        'source': 'smart_reserve',
        'timestamp': timezone.now().isoformat(),
        'data': data,
    }

    delivery = WebhookDelivery.objects.create(
        config=config,
        event_type=event_type,
        payload=payload,
        result=WebhookDelivery.Result.PENDING,
        attempts=0
    )

    execute_delivery(delivery)

def execute_delivery(delivery: WebhookDelivery):
    """
    Executes a specific delivery. Used by real-time dispatch and the retry cron.
    """
    config = delivery.config
    payload_str = json.dumps(delivery.payload)
    signature = sign_payload(payload_str, config.webhook_secret)

    delivery.attempts += 1
    t0 = time.monotonic()

    try:
        resp = requests.post(
            config.webhook_url,
            data=payload_str,
            timeout=8,
            headers={
                'Content-Type': 'application/json',
                'X-SmartReserve-Event': delivery.event_type,
                'X-SmartReserve-Signature': signature,
                'User-Agent': 'SmartReserve-Webhook/1.0',
            },
        )
        latency_ms = int((time.monotonic() - t0) * 1000)
        delivery.latency_ms = latency_ms
        delivery.status_code = resp.status_code
        delivery.response_body = resp.text[:500]

        if 200 <= resp.status_code < 300:
            delivery.result = WebhookDelivery.Result.SUCCESS
            delivery.error_message = ""
            delivery.next_retry = None
        else:
            _handle_failure(delivery, f"HTTP {resp.status_code}")

    except Exception as e:
        latency_ms = int((time.monotonic() - t0) * 1000)
        delivery.latency_ms = latency_ms
        _handle_failure(delivery, str(e)[:200])

    delivery.save()

def _handle_failure(delivery: WebhookDelivery, error_msg: str):
    logger.warning(f"[WEBHOOK] Delivery {delivery.id} failed: {error_msg}")
    delivery.error_message = error_msg
    if delivery.attempts >= MAX_RETRIES:
        delivery.result = WebhookDelivery.Result.FAILED
        delivery.next_retry = None
    else:
        delivery.result = WebhookDelivery.Result.PENDING
        # Exponential backoff: 5m, 10m, 20m, 40m...
        backoff_minutes = RETRY_BACKOFF_BASE_MINUTES * (2 ** (delivery.attempts - 1))
        delivery.next_retry = timezone.now() + timedelta(minutes=backoff_minutes)
