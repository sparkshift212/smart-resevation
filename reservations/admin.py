"""
Django admin configuration for the reservations app.
Provides a rich, filterable admin interface for all core models.
"""

from django.contrib import admin
from django.utils.html import format_html
from .models import Layout, Table, Client, Reservation, IntegrationSource, Pack, PackCategory, Product, ProductCategory


# ─────────────────────────────────────────────────────────────────────────────
# Layout Admin
# ─────────────────────────────────────────────────────────────────────────────
@admin.register(Layout)
class LayoutAdmin(admin.ModelAdmin):
    list_display  = ('name', 'preview_image', 'is_active', 'created_at')
    list_filter   = ('is_active',)
    search_fields = ('name',)
    readonly_fields = ('preview_image', 'created_at', 'updated_at')

    def preview_image(self, obj):
        if obj.image:
            return format_html(
                '<img src="{}" style="height:60px; border-radius:4px;"/>',
                obj.image.url,
            )
        return '—'
    preview_image.short_description = 'Preview'


# ─────────────────────────────────────────────────────────────────────────────
# Table Admin (with inline-friendly layout)
# ─────────────────────────────────────────────────────────────────────────────
@admin.register(Table)
class TableAdmin(admin.ModelAdmin):
    list_display  = ('label', 'layout', 'seats', 'shape', 'status', 'pos_x', 'pos_y')
    list_filter   = ('status', 'shape', 'layout')
    search_fields = ('label', 'notes')
    list_editable = ('status',)
    fieldsets = (
        ('Identity', {
            'fields': ('layout', 'label', 'seats', 'shape', 'status', 'notes')
        }),
        ('Canvas Position', {
            'fields': (('pos_x', 'pos_y'), ('width', 'height')),
            'description': 'Values are percentages relative to the layout image.',
        }),
        ('Timestamps', {
            'fields': ('created_at', 'updated_at'),
            'classes': ('collapse',),
        }),
    )
    readonly_fields = ('created_at', 'updated_at')


# ─────────────────────────────────────────────────────────────────────────────
# Client Admin
# ─────────────────────────────────────────────────────────────────────────────
class ReservationInline(admin.TabularInline):
    """Shows recent reservations directly on the Client detail page."""
    model  = Reservation
    extra  = 0
    fields = ('date', 'start_time', 'table', 'party_size', 'status', 'source')
    readonly_fields = ('date', 'start_time', 'table', 'party_size', 'status', 'source')
    can_delete = False
    show_change_link = True
    ordering = ('-date',)
    max_num = 10


@admin.register(Client)
class ClientAdmin(admin.ModelAdmin):
    list_display  = ('full_name', 'email', 'phone', 'created_at')
    search_fields = ('first_name', 'last_name', 'email', 'phone')
    readonly_fields = ('created_at',)
    inlines = [ReservationInline]


# ─────────────────────────────────────────────────────────────────────────────
# Integration Source Admin
# ─────────────────────────────────────────────────────────────────────────────
@admin.register(IntegrationSource)
class IntegrationSourceAdmin(admin.ModelAdmin):
    list_display = ('name', 'is_active', 'created_at')
    list_filter  = ('is_active',)
    search_fields = ('name',)
    readonly_fields = ('created_at', 'updated_at', 'key_hash')


# ─── Website Sync ─────────────────────────────────────────────────────────────

from .models_sync import WebsiteSyncConfig, WebhookDelivery

@admin.register(WebsiteSyncConfig)
class WebsiteSyncConfigAdmin(admin.ModelAdmin):
    list_display = ('id', 'webhook_url', 'updated_at')

@admin.register(WebhookDelivery)
class WebhookDeliveryAdmin(admin.ModelAdmin):
    list_display = ('event_type', 'result', 'status_code', 'latency_ms', 'sent_at')
    list_filter = ('result', 'event_type')
    search_fields = ('event_type', 'response_body')


# ─── Packs Admin ──────────────────────────────────────────────────────────────

@admin.register(PackCategory)
class PackCategoryAdmin(admin.ModelAdmin):
    list_display = ('name',)

@admin.register(Pack)
class PackAdmin(admin.ModelAdmin):
    list_display = ('name', 'category', 'price', 'badge', 'is_active', 'bookings_count')
    list_filter = ('is_active', 'category', 'badge')
    search_fields = ('name', 'description')
    list_editable = ('is_active',)

# ─── Products Admin ───────────────────────────────────────────────────────────

@admin.register(ProductCategory)
class ProductCategoryAdmin(admin.ModelAdmin):
    list_display = ('name',)

@admin.register(Product)
class ProductAdmin(admin.ModelAdmin):
    list_display = ('name', 'category', 'price', 'is_active')
    list_filter = ('is_active', 'category')
    search_fields = ('name', 'description')
    list_editable = ('is_active',)

# ─────────────────────────────────────────────────────────────────────────────
# Reservation Admin
# ─────────────────────────────────────────────────────────────────────────────
@admin.register(Reservation)
class ReservationAdmin(admin.ModelAdmin):
    list_display  = (
        'id', 'client', 'table', 'date', 'start_time',
        'party_size', 'coloured_status', 'source', 'integration_source', 'created_at',
    )
    list_filter   = ('status', 'source', 'integration_source', 'date', 'table__layout')
    search_fields = ('client__first_name', 'client__last_name', 'client__email',
                     'table__label', 'external_id')
    date_hierarchy = 'date'
    readonly_fields = ('created_at', 'updated_at', 'external_id')
    fieldsets = (
        ('Booking Details', {
            'fields': ('client', 'table', 'date', 'start_time',
                       'party_size', 'pack', 'products', 'special_requests')
        }),
        ('Status & Source', {
            'fields': ('status', 'source', 'integration_source', 'external_id')
        }),
        ('Timestamps', {
            'fields': ('created_at', 'updated_at'),
            'classes': ('collapse',),
        }),
    )

    STATUS_COLOURS = {
        'pending':   '#f59e0b',
        'confirmed': '#10b981',
        'seated':    '#3b82f6',
        'completed': '#6b7280',
        'cancelled': '#ef4444',
        'no_show':   '#dc2626',
    }

    def coloured_status(self, obj):
        colour = self.STATUS_COLOURS.get(obj.status, '#000')
        return format_html(
            '<span style="color:{};font-weight:600;">{}</span>',
            colour,
            obj.get_status_display(),
        )
    coloured_status.short_description = 'Status'
    coloured_status.admin_order_field = 'status'
