"""
Serializers for the Smart Reserve API.

Design decisions:
- Read serializers are "fat" (include nested objects for GET responses).
- Write serializers are "lean" (accept only FK IDs for POST/PUT/PATCH).
- Validation is the first line of defence against bad data.
"""

from django.utils import timezone
from rest_framework import serializers
from .models import Layout, Table, Client, Reservation, Pack, PackCategory, Category, Blueprint, Product, ProductCategory


# ─────────────────────────────────────────────────────────────────────────────
# Blueprint
# ─────────────────────────────────────────────────────────────────────────────
class BlueprintSerializer(serializers.ModelSerializer):
    name = serializers.CharField(source='layout.name', read_only=True)
    image = serializers.ImageField(source='layout.image', read_only=True)
    is_active = serializers.BooleanField(source='layout.is_active', read_only=True)
    table_count = serializers.SerializerMethodField()
    tables_count = serializers.SerializerMethodField()
    
    tables = serializers.SerializerMethodField()
    
    class Meta:
        model = Blueprint
        fields = ['id', 'layout', 'name', 'image', 'is_active', 'table_count', 'tables_count', 'tables']

    def get_table_count(self, obj):
        return obj.layout.tables.count()

    def get_tables_count(self, obj):
        return self.get_table_count(obj)

    def get_tables(self, obj):
        from .serializers import TableWithPacksSerializer
        return TableWithPacksSerializer(obj.layout.tables.all(), many=True).data


# ─────────────────────────────────────────────────────────────────────────────
# Layout
# ─────────────────────────────────────────────────────────────────────────────
class LayoutSerializer(serializers.ModelSerializer):
    table_count = serializers.SerializerMethodField()
    tables_count = serializers.SerializerMethodField()
    tables = serializers.SerializerMethodField()

    class Meta:
        model = Layout
        fields = ['id', 'name', 'image', 'is_active', 'table_count', 'tables_count', 'tables', 'created_at']
        read_only_fields = ['created_at']

    def get_table_count(self, obj):
        # Use len() to prevent N+1 queries if prefetched
        return len(obj.tables.all())

    def get_tables_count(self, obj):
        return self.get_table_count(obj)

    def get_tables(self, obj):
        from .serializers import TableWithPacksSerializer
        return TableWithPacksSerializer(obj.tables.all(), many=True).data


# ─────────────────────────────────────────────────────────────────────────────
# Category
# ─────────────────────────────────────────────────────────────────────────────
class CategorySerializer(serializers.ModelSerializer):
    class Meta:
        model = Category
        fields = ['id', 'name', 'description']


# ─────────────────────────────────────────────────────────────────────────────
# Table
# ─────────────────────────────────────────────────────────────────────────────
class TableSerializer(serializers.ModelSerializer):
    layout_name = serializers.CharField(source='layout.name', read_only=True)

    class Meta:
        model = Table
        fields = [
            'id', 'layout', 'layout_name', 'label', 'seats',
            'shape', 'status', 'pos_x', 'pos_y', 'width', 'height',
            'category', 'packs', 'products', 'confidence'
        ]

    def validate_seats(self, value):
        if value < 1 or value > 50:
            raise serializers.ValidationError("Seats must be between 1 and 50.")
        return value

    def validate(self, data):
        for f in ('pos_x', 'pos_y', 'width', 'height'):
            val = data.get(f)
            if val is not None and not (0 <= val <= 100):
                raise serializers.ValidationError({f: "Must be 0-100%."})
        return data


class TablePositionSerializer(serializers.ModelSerializer):
    class Meta:
        model = Table
        fields = ['id', 'pos_x', 'pos_y', 'width', 'height', 'label', 'seats', 'shape', 'confidence']


# ─────────────────────────────────────────────────────────────────────────────
# Client
# ─────────────────────────────────────────────────────────────────────────────
class ClientSerializer(serializers.ModelSerializer):
    class Meta:
        model = Client
        fields = ['id', 'first_name', 'last_name', 'full_name', 'email', 'phone']


# ─────────────────────────────────────────────────────────────────────────────
# Reservation
# ─────────────────────────────────────────────────────────────────────────────
class ReservationReadSerializer(serializers.ModelSerializer):
    client = ClientSerializer(read_only=True)
    table  = TableSerializer(read_only=True)
    status_display = serializers.CharField(source='get_status_display', read_only=True)
    source_display = serializers.CharField(source='get_source_display', read_only=True)
    integration_source_name = serializers.CharField(source='integration_source.name', read_only=True)

    pack_name = serializers.CharField(source='pack.name', read_only=True)

    class Meta:
        model = Reservation
        fields = [
            'id', 'client', 'table', 'date', 'start_time', 'party_size',
            'status', 'status_display', 'source', 'source_display',
            'special_requests', 'total_price', 'external_id', 'integration_source_name',
            'pack', 'pack_name', 'products', 'created_at', 'updated_at'
        ]


class ReservationWriteSerializer(serializers.ModelSerializer):
    class Meta:
        model = Reservation
        fields = [
            'client', 'table', 'date', 'start_time', 'party_size',
            'status', 'source', 'special_requests', 'external_id', 'pack', 'products'
        ]

    def validate_date(self, value):
        if value < timezone.now().date():
            raise serializers.ValidationError("Date cannot be in the past.")
        return value

    def validate(self, data):
        table = data.get('table') or (self.instance.table if self.instance else None)
        date = data.get('date') or (self.instance.date if self.instance else None)
        time = data.get('start_time') or (self.instance.start_time if self.instance else None)
        size = data.get('party_size') or (self.instance.party_size if self.instance else None)
        status_val = data.get('status') or (self.instance.status if self.instance else 'pending')

        errors = {}

        if table and size and size > table.seats:
            errors['party_size'] = f"Size {size} exceeds table capacity {table.seats}."

        if table and date and time and status_val in ['pending', 'confirmed', 'seated']:
            # Overlap detection
            conflict = Reservation.objects.filter(
                table=table, date=date, start_time=time,
                status__in=['pending', 'confirmed', 'seated']
            )
            if self.instance: 
                conflict = conflict.exclude(pk=self.instance.pk)
                
            if conflict.exists():
                errors['table'] = f"Table {table.label} is already booked at this time."

        # Pack Availability Validation
        pack = data.get('pack') or (self.instance.pack if self.instance else None)
        if table and pack:
            if not table.packs.filter(id=pack.id).exists():
                errors['pack'] = f"Pack '{pack.name}' is not available for Table {table.label}."

        if errors:
            raise serializers.ValidationError(errors)

        return data

    def to_representation(self, instance):
        return ReservationReadSerializer(instance, context=self.context).data


class AvailabilityQuerySerializer(serializers.Serializer):
    date       = serializers.DateField(required=True)
    start_time = serializers.TimeField(required=True)
    party_size = serializers.IntegerField(required=False, min_value=1, default=1)


class IngestSerializer(serializers.Serializer):
    name          = serializers.CharField(required=False)
    customer_name = serializers.CharField(required=False)
    first_name    = serializers.CharField(required=False)
    last_name     = serializers.CharField(required=False)
    email         = serializers.EmailField(required=False)
    phone         = serializers.CharField(required=False)
    date          = serializers.CharField(required=False)
    time          = serializers.CharField(required=False)
    datetime      = serializers.CharField(required=False)
    guests        = serializers.IntegerField(required=False)
    party_size    = serializers.IntegerField(required=False)
    status        = serializers.CharField(required=False, default='pending')
    external_id   = serializers.CharField(required=False, default='')
    special_requests = serializers.CharField(required=False, default='')

    def validate(self, data):
        if not (data.get('name') or data.get('customer_name') or data.get('first_name')):
            raise serializers.ValidationError("Name is required.")
        if not (data.get('datetime') or (data.get('date') and data.get('time'))):
            raise serializers.ValidationError("Date and Time are required.")
        if data.get('guests') is None and data.get('party_size') is None:
            raise serializers.ValidationError("Party size is required.")
        return data


class StatusUpdateSerializer(serializers.Serializer):
    status = serializers.ChoiceField(choices=Reservation.Status.choices)


# ─── Product Serializers ──────────────────────────────────────────────────────

class ProductSerializer(serializers.ModelSerializer):
    category_id = serializers.PrimaryKeyRelatedField(
        queryset=ProductCategory.objects.all(), 
        source='category',
        error_messages={'required': 'Please select a category.', 'null': 'Please select a category.'}
    )
    category_name = serializers.CharField(source='category.name', read_only=True)

    class Meta:
        model = Product
        fields = ['id', 'name', 'price', 'category_name', 'category_id', 'is_active', 'description', 'image']

class ProductCategorySerializer(serializers.ModelSerializer):
    products = ProductSerializer(many=True, read_only=True)

    class Meta:
        model = ProductCategory
        fields = ['id', 'name', 'description', 'products']


# ─────────────────────────────────────────────────────────────────────────────
# Packs & Add-ons
# ─────────────────────────────────────────────────────────────────────────────

class PackCategorySerializer(serializers.ModelSerializer):
    class Meta:
        model = PackCategory
        fields = ['id', 'name', 'description']

class PackSerializer(serializers.ModelSerializer):
    category_name = serializers.CharField(source='category.name', read_only=True)

    # Fix #4: Guard the layout→Blueprint→Layout name chain so a NULL layout
    # (after Blueprint deletion) returns None rather than raising AttributeError.
    layout_name = serializers.SerializerMethodField()
    badge_display = serializers.CharField(source='get_badge_display', read_only=True)

    class Meta:
        model = Pack
        fields = [
            'id', 'category', 'category_name', 'layout', 'layout_name', 'name', 'description',
            'price', 'image', 'badge', 'badge_display', 'is_active',
            # Fix #15: Removed 'items' — the dead self-M2M is no longer in the model.
            'tables', 'products', 'bookings_count', 'revenue_generated', 'created_at', 'max_product_selection'
        ]

    def get_layout_name(self, obj):
        """Safe access: Blueprint(obj.layout) → Layout(blueprint.layout) → name."""
        try:
            return obj.layout.layout.name
        except AttributeError:
            return None

    # Fix #2: Enforce max_product_selection at the API level.
    # This prevents a crafted POST/PATCH from attaching more products than
    # the pack's own limit, regardless of what the frontend sends.
    def validate(self, data):
        products = data.get('products')
        max_sel = data.get('max_product_selection') or (
            self.instance.max_product_selection if self.instance else None
        )
        if products is not None and max_sel is not None:
            if len(products) > max_sel:
                raise serializers.ValidationError({
                    'products': (
                        f"You selected {len(products)} products but this pack's "
                        f"max_product_selection limit is {max_sel}."
                    )
                })

        # Fix #7 (serializer layer): reject non-positive prices explicitly so
        # the API returns a clear error message even if the model validator
        # is somehow bypassed (e.g. admin bulk update).
        price = data.get('price')
        if price is not None and price <= 0:
            raise serializers.ValidationError({'price': 'Price must be greater than zero.'})

        return data

    def to_representation(self, instance):
        rep = super().to_representation(instance)
        # Use simple nested objects for read — no extra queries because the
        # PackViewSet queryset already prefetches 'products' and 'tables'.
        rep['products'] = [{'id': p.id, 'name': p.name, 'price': str(p.price)} for p in instance.products.all()]
        rep['tables'] = [{'id': t.id, 'label': t.label} for t in instance.tables.all()]
        return rep

class TableWithPacksSerializer(serializers.ModelSerializer):
    packs = PackSerializer(many=True, read_only=True)
    products = ProductSerializer(many=True, read_only=True)
    
    class Meta:
        model = Table
        fields = [
            'id', 'label', 'seats', 'shape', 'status', 
            'pos_x', 'pos_y', 'width', 'height', 'packs', 'products'
        ]
