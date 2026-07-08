"""
WebsiteSync models — API keys, webhook config, and client branding.

These are singleton-style models: one row per integration type.
The admin/UI always reads/writes the single active record.
"""

import hashlib
import uuid

from django.db import models


# ─── Website Sync Integration Settings ───────────────────────────────────────

class WebsiteSyncConfig(models.Model):
    """
    Stores the active website integration configuration.
    Singleton pattern: always work with WebsiteSyncConfig.get_or_create_singleton().

    API keys are stored in full here (unlike IntegrationSource which hashes them)
    because the UI needs to be able to display / copy the public key, and
    optionally reveal the secret key.
    """

    # ── API Credentials ───────────────────────────────────────────────────────
    public_key = models.CharField(
        max_length=120,
        blank=True,
        default='',
        help_text="Public-facing API key (safe to expose in embed scripts)",
    )
    secret_key = models.CharField(
        max_length=120,
        blank=True,
        default='',
        help_text="Secret API key — reveal only on explicit user request",
    )

    # ── Webhook ───────────────────────────────────────────────────────────────
    webhook_url = models.URLField(
        max_length=500,
        blank=True,
        default='',
        help_text="URL that receives POST events from this system",
    )
    webhook_secret = models.CharField(
        max_length=120,
        blank=True,
        default='',
        help_text="HMAC signing secret for verifying webhook payloads",
    )

    # ── Trigger toggles ───────────────────────────────────────────────────────
    trigger_new_reservation  = models.BooleanField(default=True)
    trigger_cancellation     = models.BooleanField(default=True)
    trigger_payment_success  = models.BooleanField(default=True)
    trigger_guest_message    = models.BooleanField(default=False)

    # ── Branding ──────────────────────────────────────────────────────────────
    accent_color = models.CharField(
        max_length=7,
        default='#1F4EE5',
        help_text="Hex colour used for buttons and links in the booking widget",
    )
    background_color = models.CharField(
        max_length=7,
        default='#0A0A0B',
        help_text="Main widget background color",
    )
    card_color = models.CharField(
        max_length=30,
        default='rgba(255, 255, 255, 0.03)',
        help_text="Reservation and table cards background",
    )
    text_color = models.CharField(
        max_length=7,
        default='#FFFFFF',
        help_text="Titles, labels, and paragraphs color",
    )
    font_family = models.CharField(
        max_length=50,
        default='Montserrat',
        help_text="Font family for the booking widget",
    )
    button_radius = models.CharField(
        max_length=10,
        default='16px',
        help_text="Button corner radius",
    )
    brand_logo = models.ImageField(
        upload_to='website_sync/logos/',
        null=True,
        blank=True,
        help_text="PNG or SVG logo to display on the booking page (max 2 MB)",
    )
    venue_name = models.CharField(
        max_length=120,
        blank=True,
        default='',
        help_text="Venue name shown in the mobile booking preview",
    )

    # ── Metadata ──────────────────────────────────────────────────────────────
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name        = 'Website Sync Config'
        verbose_name_plural = 'Website Sync Configs'

    def __str__(self):
        return f"Website Sync Config (updated {self.updated_at:%Y-%m-%d %H:%M})"

    @classmethod
    def get_singleton(cls):
        """
        Always return the single config row.
        Creates it with sensible defaults (including generated API keys) if missing.
        """
        obj, created = cls.objects.get_or_create(pk=1)
        if created:
            obj.public_key  = f"pk_live_{uuid.uuid4().hex[:24]}"
            obj.secret_key  = f"sk_live_{uuid.uuid4().hex[:32]}"
            obj.webhook_secret = uuid.uuid4().hex
            obj.save()
        return obj


# ─── Webhook Delivery Log ─────────────────────────────────────────────────────

class WebhookDelivery(models.Model):
    """
    Records every outgoing webhook call for debugging and retries.
    """
    class Result(models.TextChoices):
        SUCCESS = 'success', 'Success'
        FAILED  = 'failed',  'Failed'
        PENDING = 'pending',  'Pending'

    config      = models.ForeignKey(
        WebsiteSyncConfig,
        on_delete=models.CASCADE,
        related_name='deliveries',
    )
    event_type  = models.CharField(max_length=60)
    payload     = models.JSONField(default=dict)
    result      = models.CharField(
        max_length=10,
        choices=Result.choices,
        default=Result.PENDING,
    )
    status_code = models.PositiveSmallIntegerField(null=True, blank=True)
    response_body = models.TextField(blank=True)
    error_message = models.TextField(blank=True)
    sent_at     = models.DateTimeField(auto_now_add=True)
    latency_ms  = models.PositiveIntegerField(null=True, blank=True)
    attempts    = models.PositiveSmallIntegerField(default=0)
    next_retry  = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ['-sent_at']
        verbose_name        = 'Webhook Delivery'
        verbose_name_plural = 'Webhook Deliveries'

    def __str__(self):
        return f"[{self.result}] {self.event_type} → {self.config.webhook_url}"
