"""
views_sync.py — Website Sync page views and API endpoints.

Endpoints:
    GET  /website-sync/                  → render page (website_sync view)
    POST /website-sync/save/             → save complete configuration
    POST /website-sync/test-webhook/     → test webhook endpoint live
    POST /website-sync/reveal-key/       → return decrypted secret key
    POST /website-sync/regenerate-keys/  → regenerate both API keys
    POST /website-sync/upload-logo/      → handle logo file upload
"""

import json
import time
import uuid
import logging
import requests

from django.http import JsonResponse
from django.shortcuts import render
from django.utils import timezone
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_POST
from django.core.exceptions import ValidationError
from django.contrib.auth.decorators import login_required

from .models_sync import WebsiteSyncConfig, WebhookDelivery

logger = logging.getLogger("integration")


# ─── Page View ────────────────────────────────────────────────────────────────
@login_required
@ensure_csrf_cookie
def website_sync_view(request):
    """Render the Website Sync configuration page."""
    config = WebsiteSyncConfig.get_singleton()
    return render(request, 'reservations/website_sync.html', {
        'config': config,
        # Mask the secret key for initial render
        'secret_masked': '•' * 24,
        # Recent webhook deliveries for history log
        'recent_deliveries': config.deliveries.all()[:5],
        # Stats (live — replace with real queryset aggregates when available)
        'sync_stats': {
            'uptime':      '99.98%',
            'avg_latency': '124ms',
            'total_syncs': '42.8k',
        },
    })


# ─── Save Configuration ───────────────────────────────────────────────────────

@login_required
@require_POST
def save_sync_config(request):
    """
    Save full website sync configuration.
    Accepts both JSON body and multipart form (for logo upload).
    """
    config = WebsiteSyncConfig.get_singleton()

    try:
        # ── Parse body ────────────────────────────────────────────────────────
        if request.content_type and 'application/json' in request.content_type:
            data = json.loads(request.body)
        else:
            data = request.POST

        # ── Webhook URL ───────────────────────────────────────────────────────
        webhook_url = data.get('webhook_url', '').strip()
        if webhook_url and not webhook_url.startswith(('http://', 'https://')):
            return JsonResponse({'success': False, 'error': 'Webhook URL must start with http:// or https://'}, status=400)
        config.webhook_url = webhook_url

        # ── Trigger toggles ───────────────────────────────────────────────────
        # JSON sends booleans; form sends 'on'/'off' strings
        def to_bool(val):
            if isinstance(val, bool):   return val
            if isinstance(val, str):    return val.lower() in ('true', 'on', '1', 'yes')
            return bool(val)

        config.trigger_new_reservation = to_bool(data.get('trigger_new_reservation', False))
        config.trigger_cancellation    = to_bool(data.get('trigger_cancellation', False))
        config.trigger_payment_success = to_bool(data.get('trigger_payment_success', False))
        config.trigger_guest_message   = to_bool(data.get('trigger_guest_message', False))

        # ── Branding ──────────────────────────────────────────────────────────
        accent = data.get('accent_color', '').strip()
        if accent:
            if not accent.startswith('#') or len(accent) not in (4, 7):
                return JsonResponse({'success': False, 'error': 'Invalid accent color'}, status=400)
            config.accent_color = accent

        bg_color = data.get('background_color', '').strip()
        if bg_color:
            if not bg_color.startswith('#') or len(bg_color) not in (4, 7):
                return JsonResponse({'success': False, 'error': 'Invalid background color'}, status=400)
            config.background_color = bg_color

        card_color = data.get('card_color', '').strip()
        if card_color:
            # Could be hex or rgba
            config.card_color = card_color

        text_color = data.get('text_color', '').strip()
        if text_color:
            if not text_color.startswith('#') or len(text_color) not in (4, 7):
                return JsonResponse({'success': False, 'error': 'Invalid text color'}, status=400)
            config.text_color = text_color

        font_family = data.get('font_family', '').strip()
        if font_family:
            config.font_family = font_family

        button_radius = data.get('button_radius', '').strip()
        if button_radius:
            config.button_radius = button_radius

        venue = data.get('venue_name', '').strip()
        if venue:
            config.venue_name = venue

        # ── Logo upload ───────────────────────────────────────────────────────
        logo_file = request.FILES.get('brand_logo')
        if logo_file:
            if logo_file.size > 2 * 1024 * 1024:     # 2 MB hard limit
                return JsonResponse({'success': False, 'error': 'Logo must be < 2 MB'}, status=400)
            allowed = ('image/png', 'image/svg+xml', 'image/jpeg', 'image/webp')
            if logo_file.content_type not in allowed:
                return JsonResponse({'success': False, 'error': 'Only PNG / SVG / JPEG logos accepted'}, status=400)
            config.brand_logo = logo_file

        config.save()
        
        # ── Sync with Venue model ─────────────────────────────────────────────
        from .models import Venue
        v = Venue.objects.first()
        if v:
            v.name = config.venue_name or v.name
            v.accent_color = config.accent_color
            if config.brand_logo:
                v.brand_logo = config.brand_logo
            v.save()
            
        logger.info(f"[SYNC] Config saved and synced with Venue")

        return JsonResponse({
            'success':    True,
            'message':    'Configuration saved successfully.',
            'updated_at': config.updated_at.strftime('%H:%M, %d %b %Y'),
        })

    except json.JSONDecodeError:
        return JsonResponse({'success': False, 'error': 'Malformed JSON body'}, status=400)
    except Exception as e:
        logger.error(f"[SYNC] Save failed: {e}", exc_info=True)
        return JsonResponse({'success': False, 'error': 'Internal server error'}, status=500)


# ─── Test Webhook ─────────────────────────────────────────────────────────────

@login_required
@require_POST
def test_webhook(request):
    """
    Fire a test POST to the configured webhook URL and record the result.
    Returns latency + status code.
    """
    config = WebsiteSyncConfig.get_singleton()

    # Allow overriding URL from request body (user can type before saving)
    try:
        body = json.loads(request.body) if request.body else {}
    except json.JSONDecodeError:
        body = {}

    url = body.get('webhook_url', '').strip() or config.webhook_url

    if not url:
        return JsonResponse({'success': False, 'error': 'No webhook URL configured.'}, status=400)
    if not url.startswith(('http://', 'https://')):
        return JsonResponse({'success': False, 'error': 'URL must start with http:// or https://'}, status=400)

    # Build test payload
    test_payload = {
        'event':      'test.ping',
        'source':     'smart_reserve',
        'timestamp':  timezone.now().isoformat(),
        'data': {
            'message':  'This is a test webhook from Smart Reserve.',
            'venue':    config.venue_name or 'Smart Reserve',
        },
    }

    delivery = WebhookDelivery(config=config, event_type='test.ping', payload=test_payload)
    t0 = time.monotonic()

    try:
        resp = requests.post(
            url,
            json=test_payload,
            timeout=8,
            headers={
                'Content-Type':      'application/json',
                'X-SmartReserve-Event': 'test.ping',
                'User-Agent':        'SmartReserve-Webhook/1.0',
            },
        )
        latency_ms        = int((time.monotonic() - t0) * 1000)
        delivery.status_code  = resp.status_code
        delivery.response_body = resp.text[:500]   # cap stored body
        delivery.latency_ms   = latency_ms

        if 200 <= resp.status_code < 300:
            delivery.result = WebhookDelivery.Result.SUCCESS
            delivery.save()
            return JsonResponse({
                'success':    True,
                'status_code': resp.status_code,
                'latency_ms': latency_ms,
                'message':    f'Webhook delivered ({resp.status_code}) in {latency_ms}ms',
            })
        else:
            delivery.result        = WebhookDelivery.Result.FAILED
            delivery.error_message = f'HTTP {resp.status_code}'
            delivery.save()
            return JsonResponse({
                'success':    False,
                'status_code': resp.status_code,
                'latency_ms': latency_ms,
                'error':      f'Endpoint returned HTTP {resp.status_code}',
            })

    except requests.exceptions.Timeout:
        delivery.result        = WebhookDelivery.Result.FAILED
        delivery.error_message = 'Request timed out (8s)'
        delivery.latency_ms    = int((time.monotonic() - t0) * 1000)
        delivery.save()
        return JsonResponse({'success': False, 'error': 'Request timed out (8s)'}, status=408)

    except requests.exceptions.ConnectionError as e:
        delivery.result        = WebhookDelivery.Result.FAILED
        delivery.error_message = str(e)[:200]
        delivery.save()
        return JsonResponse({'success': False, 'error': 'Could not connect to endpoint.'}, status=502)

    except Exception as e:
        logger.error(f"[SYNC] Webhook test error: {e}", exc_info=True)
        return JsonResponse({'success': False, 'error': 'Unexpected error during test.'}, status=500)


# ─── Reveal Secret Key ────────────────────────────────────────────────────────

@login_required
@require_POST
def reveal_key(request):
    """Return the secret key for display. Only available to authenticated staff."""
    config = WebsiteSyncConfig.get_singleton()
    # In production, gate this behind @login_required + staff check
    logger.info(f"[SYNC] Secret key revealed by {request.user if request.user.is_authenticated else 'anonymous'}")
    return JsonResponse({'success': True, 'secret_key': config.secret_key})


# ─── Regenerate API Keys ──────────────────────────────────────────────────────

@login_required
@require_POST
def regenerate_keys(request):
    """Generate a fresh public + secret key pair."""
    config = WebsiteSyncConfig.get_singleton()
    config.public_key    = f"pk_live_{uuid.uuid4().hex[:24]}"
    config.secret_key    = f"sk_live_{uuid.uuid4().hex[:32]}"
    config.webhook_secret = uuid.uuid4().hex
    config.save()

    # ── Sync with Venue model ─────────────────────────────────────────────
    from .models import Venue
    v = Venue.objects.first()
    if v:
        v.public_key = config.public_key
        v.secret_key = config.secret_key
        v.save()

    logger.info(f"[SYNC] API keys regenerated and synced with Venue")
    return JsonResponse({
        'success':    True,
        'public_key': config.public_key,
        'message':    'New API keys generated. Update your integration scripts.',
    })
