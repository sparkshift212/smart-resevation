"""
Core data models for the Smart Reserve restaurant reservation system.

Relationships overview:
  Layout              ──< Table        (one layout holds many tables)
  Client              ──< Reservation  (one client can have many reservations)
  Table               ──< Reservation  (one table can have many reservations over time)
  IntegrationSource   ──< Reservation  (one source can send many reservations)
"""

from django.db import models
from django.core.validators import MinValueValidator, RegexValidator


# ─────────────────────────────────────────────────────────────────────────────
# Layout — stores the uploaded floor-plan image that AI will analyse
# ─────────────────────────────────────────────────────────────────────────────
class Layout(models.Model):
    """
    Represents one snapshot of the restaurant floor plan.
    The admin uploads an image; the AI detection pipeline reads this image
    and auto-creates Table objects positioned on it.
    """

    name = models.CharField(
        max_length=120,
        unique=True,
        help_text="Human-readable label, e.g. 'Main Hall – Summer 2025'",
    )
    image = models.CharField(
        max_length=500,
        help_text="Floor-plan image URL or path.",
    )

    is_active = models.BooleanField(
        default=False,
        help_text="Only one layout should be active at a time (the live floor plan)",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-created_at']
        verbose_name = 'Layout'
        verbose_name_plural = 'Layouts'

    def __str__(self):
        active = ' ✓ ACTIVE' if self.is_active else ''
        return f"{self.name}{active}"

    def save(self, *args, **kwargs):
        """Ensure only one layout is active at a time."""
        if self.is_active:
            Layout.objects.exclude(pk=self.pk).update(is_active=False)
        super().save(*args, **kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# Table — a physical table inside the restaurant
# ─────────────────────────────────────────────────────────────────────────────
class Table(models.Model):
    """
    Represents one dining table.

    Position (x, y) and size (width, height) are stored in *percentage* units
    relative to the layout image dimensions, so the front-end can scale them
    to any screen size without recalculation.

    Shape is important for AI detection output and for the drag-and-drop
    canvas rendered in the admin dashboard.
    """

    class Shape(models.TextChoices):
        ROUND     = 'round',     'Round'
        SQUARE    = 'square',    'Square'
        RECTANGLE = 'rectangle', 'Rectangle'

    class Status(models.TextChoices):
        AVAILABLE = 'available', 'Available'
        OCCUPIED  = 'occupied',  'Occupied'
        RESERVED  = 'reserved',  'Reserved'
        INACTIVE  = 'inactive',  'Inactive'

    layout = models.ForeignKey(
        Layout,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='tables',
        help_text="Floor plan this table belongs to",
    )
    label = models.CharField(
        max_length=20,
        help_text="Display label shown to clients, e.g. 'T-01', 'VIP-3'",
    )
    seats = models.PositiveSmallIntegerField(
        validators=[MinValueValidator(1)],
        help_text="Maximum number of guests this table can seat",
    )
    shape = models.CharField(
        max_length=15,
        choices=Shape.choices,
        default=Shape.ROUND,
    )
    status = models.CharField(
        max_length=15,
        choices=Status.choices,
        default=Status.AVAILABLE,
    )

    # Position on the canvas (% relative to layout image)
    pos_x = models.FloatField(
        default=0.0,
        help_text="Horizontal position as % of image width (0–100)",
    )
    pos_y = models.FloatField(
        default=0.0,
        help_text="Vertical position as % of image height (0–100)",
    )
    width = models.FloatField(
        default=5.0,
        help_text="Width as % of image width",
    )
    height = models.FloatField(
        default=5.0,
        help_text="Height as % of image height",
    )

    notes = models.TextField(blank=True, help_text="Internal notes (e.g. 'Near window')")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['label']
        verbose_name = 'Table'
        verbose_name_plural = 'Tables'

    def __str__(self):
        return f"{self.label} ({self.seats} seats – {self.get_shape_display()})"


# ─────────────────────────────────────────────────────────────────────────────
# Client — the person making the reservation
# ─────────────────────────────────────────────────────────────────────────────
class Client(models.Model):
    """
    Stores guest contact details.
    A client can have many reservations across different dates/tables.
    We deliberately keep this separate from Django's User model so that
    walk-in guests and API-sourced bookings (e.g. from WordPress) don't
    require an account.
    """

    phone_validator = RegexValidator(
        regex=r'^\+?1?\d{9,15}$',
        message="Enter a valid phone number (e.g. +212612345678).",
    )

    first_name = models.CharField(max_length=80)
    last_name  = models.CharField(max_length=80)
    email = models.EmailField(unique=True)
    phone = models.CharField(
        max_length=20,
        validators=[phone_validator],
        blank=True,
    )
    notes = models.TextField(
        blank=True,
        help_text="VIP preferences, allergies, etc.",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['last_name', 'first_name']
        verbose_name = 'Client'
        verbose_name_plural = 'Clients'
        indexes = [
            models.Index(fields=['email']),
            models.Index(fields=['phone']),
        ]

    def __str__(self):
        return f"{self.first_name} {self.last_name} <{self.email}>"

    @property
    def full_name(self):
        return f"{self.first_name} {self.last_name}"


# ─────────────────────────────────────────────────────────────────────────────
# IntegrationSource — external partner with its own API key
# ─────────────────────────────────────────────────────────────────────────────
class IntegrationSource(models.Model):
    """
    Represents an external platform that sends reservations via the
    integration ingest API (e.g. WordPress, Shopify, a custom booking widget).

    Each source has its own hashed API key so we can:
      - Trace every reservation back to *which* partner created it.
      - Revoke a single partner's access without affecting others.
      - Enforce per-source rate limits in the future.

    Keys are stored as SHA-256 hex-digests — the raw key is shown only
    once at creation time and never persisted in plain text.
    """

    name = models.CharField(
        max_length=120,
        unique=True,
        help_text="Human-readable partner name, e.g. 'WordPress Site'",
    )
    key_hash = models.CharField(
        max_length=64,
        unique=True,
        db_index=True,
        help_text="SHA-256 hash of the API key (never store the raw key)",
    )
    is_active = models.BooleanField(
        default=True,
        help_text="Deactivate to revoke access without deleting history",
    )
    description = models.TextField(
        blank=True,
        help_text="Internal notes about this integration partner",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['name']
        verbose_name = 'Integration Source'
        verbose_name_plural = 'Integration Sources'

    def __str__(self):
        status = '✓' if self.is_active else '✗'
        return f"[{status}] {self.name}"


# ─────────────────────────────────────────────────────────────────────────────
# Reservation — links a Client + Table to a specific date/time slot
# ─────────────────────────────────────────────────────────────────────────────
class Reservation(models.Model):
    class Status(models.TextChoices):
        PENDING    = 'pending',    'Pending'
        CONFIRMED  = 'confirmed',  'Confirmed'
        SEATED     = 'seated',     'Seated'
        COMPLETED  = 'completed',  'Completed'
        CANCELLED  = 'cancelled',  'Cancelled'
        NO_SHOW    = 'no_show',    'No Show'

    class Source(models.TextChoices):
        ADMIN      = 'admin',     'Admin Panel'
        CLIENT_WEB = 'web',      'Client Website'
        API        = 'api',       'External API'
        PHONE      = 'phone',     'Phone Call'

    client = models.ForeignKey(Client, on_delete=models.PROTECT, related_name='reservations')
    table  = models.ForeignKey(Table, on_delete=models.PROTECT, related_name='reservations')
    integration_source = models.ForeignKey(
        IntegrationSource, on_delete=models.SET_NULL, null=True, blank=True, related_name='reservations'
    )

    date       = models.DateField(db_index=True)
    start_time = models.TimeField()
    end_time   = models.TimeField(null=True, blank=True, help_text="Estimated departure time")
    party_size = models.PositiveSmallIntegerField(validators=[MinValueValidator(1)])

    status = models.CharField(max_length=15, choices=Status.choices, default=Status.PENDING, db_index=True)
    source = models.CharField(max_length=10, choices=Source.choices, default=Source.CLIENT_WEB)
    special_requests = models.TextField(blank=True)
    external_id = models.CharField(max_length=120, null=True, blank=True, db_index=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True, db_index=True)

    class Meta:
        ordering = ['date', 'start_time']
        constraints = [
            models.UniqueConstraint(fields=['table', 'date', 'start_time'], name='unique_table_slot'),
            models.UniqueConstraint(fields=['integration_source', 'external_id'], name='unique_source_external_id'),
        ]

    def __str__(self):
        return f"[{self.status}] {self.client.full_name} — Table {self.table.label} on {self.date}"


# ─── New Models for Production Audit ──────────────────────────────────────────

class Blueprint(models.Model):
    """
    Stores technical vector/data representation of a floor plan.
    Often generated from a Layout after AI detection.
    """
    layout = models.OneToOneField(Layout, on_delete=models.CASCADE, related_name='blueprint')
    data   = models.JSONField(help_text="Full technical data of the floorplan (walls, paths, etc)")
    version = models.PositiveIntegerField(default=1)
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"Blueprint for {self.layout.name}"

class AIDetection(models.Model):
    """
    Audit log for AI detection performance and results.
    """
    layout = models.ForeignKey(Layout, on_delete=models.CASCADE, related_name='detections')
    mode   = models.CharField(max_length=20, help_text="Smart, Fast, or Accurate")
    confidence_threshold = models.FloatField()
    
    table_count = models.PositiveIntegerField()
    processing_time_ms = models.PositiveIntegerField()
    
    raw_output = models.JSONField(blank=True, null=True)
    debug_image_path = models.CharField(max_length=500, blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']
        verbose_name = 'AI Detection'
        verbose_name_plural = 'AI Detections'

# ─── Website Sync ─────────────────────────────────────────────────────────────
# Imported here so Django picks them up in the same app's migration graph.
from .models_sync import WebsiteSyncConfig, WebhookDelivery  # noqa: F401, E402
