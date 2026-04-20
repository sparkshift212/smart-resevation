"""
Serializers for the Smart Reserve API.

Design decisions:
- Read serializers are "fat" (include nested objects for GET responses).
- Write serializers are "lean" (accept only FK IDs for POST/PUT/PATCH).
- Validation is the first line of defence against bad data.
"""

from django.utils import timezone
from rest_framework import serializers
from .models import Layout, Table, Client, Reservation


# ─────────────────────────────────────────────────────────────────────────────
# Layout
# ─────────────────────────────────────────────────────────────────────────────
class LayoutSerializer(serializers.ModelSerializer):
    table_count = serializers.IntegerField(source='tables.count', read_only=True)

    class Meta:
        model = Layout
        fields = ['id', 'name', 'image', 'is_active', 'table_count', 'created_at']
        read_only_fields = ['created_at']


# ─────────────────────────────────────────────────────────────────────────────
# Table
# ─────────────────────────────────────────────────────────────────────────────
class TableSerializer(serializers.ModelSerializer):
    layout_name = serializers.CharField(source='layout.name', read_only=True)

    class Meta:
        model = Table
        fields = [
            'id', 'layout', 'layout_name', 'label', 'seats',
            'shape', 'status', 'pos_x', 'pos_y', 'width', 'height'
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
        fields = ['id', 'pos_x', 'pos_y', 'width', 'height', 'label', 'seats', 'shape']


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

    class Meta:
        model = Reservation
        fields = [
            'id', 'client', 'table', 'date', 'start_time', 'party_size',
            'status', 'status_display', 'source', 'source_display',
            'special_requests', 'external_id', 'integration_source_name',
            'created_at', 'updated_at'
        ]


class ReservationWriteSerializer(serializers.ModelSerializer):
    class Meta:
        model = Reservation
        fields = [
            'client', 'table', 'date', 'start_time', 'party_size',
            'status', 'source', 'special_requests', 'external_id'
        ]

    def validate_date(self, value):
        if value < timezone.now().date():
            raise serializers.ValidationError("Date cannot be in the past.")
        return value

    def validate(self, data):
        table, date, time = data.get('table'), data.get('date'), data.get('start_time')
        size = data.get('party_size')

        if table and size and size > table.seats:
            raise serializers.ValidationError(f"Size {size} exceeds table capacity {table.seats}.")

        if table and date and time:
            conflict = Reservation.objects.filter(
                table=table, date=date, start_time=time,
                status__in=['pending', 'confirmed', 'seated']
            )
            if self.instance: conflict = conflict.exclude(pk=self.instance.pk)
            if conflict.exists():
                raise serializers.ValidationError(f"Table {table.label} is already booked.")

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

