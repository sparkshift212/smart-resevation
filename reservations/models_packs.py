"""
Packs and Add-ons models.
Allows defining special offers, tasting menus, or event packs that clients can book.
"""

from django.db import models
from django.core.validators import MinValueValidator

class PackCategory(models.Model):
    name = models.CharField(max_length=100, unique=True)
    description = models.TextField(blank=True)
    
    class Meta:
        verbose_name = 'Pack Category'
        verbose_name_plural = 'Pack Categories'

    def __str__(self):
        return self.name

class Pack(models.Model):
    class Badge(models.TextChoices):
        POPULAR = 'popular', 'Popular'
        NEW     = 'new',     'New'
        LIMITED = 'limited', 'Limited'
        VIP     = 'vip',     'VIP'

    category = models.ForeignKey(PackCategory, on_delete=models.SET_NULL, related_name='packs', null=True, blank=True)

    # Fix #1: Changed on_delete=CASCADE → SET_NULL so that deleting a Blueprint
    # does NOT cascade-delete all packs that referenced it.  Packs survive with
    # layout=None and can be re-linked or archived manually.
    layout = models.ForeignKey('Blueprint', on_delete=models.SET_NULL, related_name='packs', null=True, blank=True)

    tables = models.ManyToManyField('Table', related_name='packs', blank=True)
    products = models.ManyToManyField('Product', related_name='packs', blank=True)
    # Fix #5: Removed the unused self-referential M2M `items` field.
    # It was never read by the frontend or serializer and caused confusion
    # (Pack-inside-Pack semantics were never implemented).

    # Fix #6: Added unique=True to prevent duplicate pack names.
    # NOTE: If you already have duplicate names in the DB, run a data migration
    # to de-duplicate before applying this schema migration.
    name = models.CharField(max_length=150, unique=True)
    description = models.TextField(blank=True, default='')

    # Fix #7: Added MinValueValidator(0.01) so zero or negative prices are
    # rejected at the model/form level (the serializer also validates this).
    price = models.DecimalField(
        max_digits=10,
        decimal_places=2,
        validators=[MinValueValidator(0.01)]
    )
    image = models.ImageField(upload_to='packs/', null=True, blank=True)
    badge = models.CharField(max_length=20, choices=Badge.choices, blank=True, null=True)
    
    is_active = models.BooleanField(default=True, db_index=True)
    
    # Simple metrics (could be updated via signals or tasks)
    bookings_count = models.PositiveIntegerField(default=0)
    revenue_generated = models.DecimalField(max_digits=12, decimal_places=2, default=0.00)
    max_product_selection = models.PositiveIntegerField(null=True, blank=True, help_text="Maximum number of products a client can select")
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-created_at']
        verbose_name = 'Pack'
        verbose_name_plural = 'Packs'

    def __str__(self):
        return self.name
