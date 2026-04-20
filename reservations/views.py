"""
API ViewSets for Smart Reserve.

Each ViewSet maps to a resource and follows REST conventions:
    GET    /api/resource/        → list
    POST   /api/resource/        → create
    GET    /api/resource/{id}/   → retrieve
    PUT    /api/resource/{id}/   → full update
    PATCH  /api/resource/{id}/   → partial update
    DELETE /api/resource/{id}/   → destroy

Extra actions (custom endpoints) are handled with @action decorators.
"""

import uuid
import json
import logging
import hashlib
import time

logger = logging.getLogger("integration")

from django.db import transaction
from django.db.models import Count, Q
from django.shortcuts import render
from django.utils import timezone
from django.views.decorators.csrf import ensure_csrf_cookie, csrf_exempt
from django_filters.rest_framework import DjangoFilterBackend
from rest_framework import viewsets, status, filters, permissions
from rest_framework.decorators import action, api_view, authentication_classes, permission_classes
from rest_framework.permissions import AllowAny
from rest_framework.response import Response

from .models import Layout, Table, Client, Reservation, IntegrationSource
from .permissions import IsIntegrationPartner, IsDashboardUser
# AI detection is imported inside functions to prevent startup crashes if dependencies are missing.
from .services.normalization import normalize_ingest_payload
from .services.sync import upsert_reservation
from .services.response import success_response, error_response
from .serializers import (
    LayoutSerializer,
    TableSerializer,
    TablePositionSerializer,
    ClientSerializer,
    ReservationReadSerializer,
    ReservationWriteSerializer,
    AvailabilityQuerySerializer,
    IngestSerializer,
)


# ─────────────────────────────────────────────────────────────────────────────
# AI Detection Endpoint
# ─────────────────────────────────────────────────────────────────────────────
@api_view(['POST'])
@permission_classes([AllowAny])
@authentication_classes([])
def detect_tables(request):
    """
    RECEIVE blueprint image -> CREATE Layout -> RETURN Mock Detection.
    """
    from .services.ai_detection import detect_tables_from_image
    image = request.FILES.get('image')
    if not image:
        return error_response(code="NO_IMAGE", message="No image provided", status=400)

    # Cleanup old inactive drafts
    Layout.objects.filter(name__icontains="Vision Draft", is_active=False).delete()

    short_id = uuid.uuid4().hex[:8]
    
    # 2. Persist the memory file to the storage system
    from django.core.files.storage import default_storage
    file_path = default_storage.save(f"layouts/draft_{short_id}_{image.name}", image)
    image_url = default_storage.url(file_path)
    layout = Layout.objects.create(
        name=f"Vision Draft – {short_id}",
        image=image_url, # Pass the resolved URL, not the memory file
        is_active=False,
    )
    start_time_proc = time.time()
    try:
        detection_result = detect_tables_from_image(image)
        if isinstance(detection_result, list):
            detected_tables = detection_result
            floorplan_image = None
        else:
            detected_tables = detection_result.get('tables', [])
            floorplan_image = detection_result.get('floorplan_image')
    except Exception as e:
        logger.error(f"Detection error: {e}")
        detected_tables = []
        floorplan_image = None

    proc_time_ms = int((time.time() - start_time_proc) * 1000)

    # 4. Log AI Detection for Audit
    from .models import AIDetection
    from django.conf import settings
    AIDetection.objects.create(
        layout=layout,
        mode=settings.AI_DETECTION_MODE,
        confidence_threshold=settings.TABLE_DETECTION_CONFIDENCE,
        table_count=len(detected_tables),
        processing_time_ms=proc_time_ms,
        raw_output={'tables': detected_tables}
    )

    return Response({
        'status': 'ok',
        'layout_id': layout.id,
        'image_url': layout.image,
        'floorplan_image': floorplan_image,
        'count': len(detected_tables),
        'tables': detected_tables,
    })


# ─────────────────────────────────────────────────────────────────────────────
# Dashboard Stats API
# ─────────────────────────────────────────────────────────────────────────────
@api_view(['GET'])
@permission_classes([AllowAny])
@authentication_classes([])
def dashboard_stats(request):

    """Aggregate stats for the management dashboard."""
    today = timezone.now().date()
    total_tables = Table.objects.count()
    
    active_res = Reservation.objects.filter(
        date=today, 
        status__in=['pending', 'confirmed', 'seated']
    )
    
    booked_table_ids = active_res.values_list('table_id', flat=True).distinct()
    occupied_count = len(booked_table_ids)
    available_count = total_tables - occupied_count
    occupancy_pct = round((occupied_count / total_tables * 100), 1) if total_tables > 0 else 0

    from django.db.models import Sum
    covers = active_res.aggregate(total=Sum('party_size'))['total'] or 0

    upcoming = active_res.select_related('client', 'table').order_by('start_time')[:10]
    arrivals = [{
        'id': r.id,
        'guest_name': r.client.full_name,
        'initials': f"{r.client.first_name[0]}{r.client.last_name[0]}".upper(),
        'party_size': r.party_size,
        'table_label': r.table.label,
        'time': r.start_time.strftime('%H:%M'),
        'status': r.status,
    } for r in upcoming]

    return Response({
        'total_tables': total_tables,
        'available_tables': available_count,
        'occupied_tables': occupied_count,
        'occupancy_pct': occupancy_pct,
        'reservations_today': active_res.count(),
        'covers_today': covers,
        'upcoming_arrivals': arrivals,
    })


# ─────────────────────────────────────────────────────────────────────────────
# External Ingest View (Standalone)
# ─────────────────────────────────────────────────────────────────────────────
@api_view(['POST'])
@authentication_classes([])
@permission_classes([AllowAny])
def ingest_reservation(request):
    """
    Standalone ingestion endpoint for external sources like WordPress.
    """
    api_key = request.headers.get("X-Api-Key")
    from decouple import config
    api_keys = config('API_KEYS', default='').split(',')

    if api_key not in api_keys or not api_key:
        return Response({"error": "Unauthorized"}, status=401)

    data = request.data

    # 1. Resolve or create the IntegrationSource
    hashed = hashlib.sha256(api_key.encode()).hexdigest()
    source, _ = IntegrationSource.objects.get_or_create(
        key_hash=hashed,
        defaults={
            'name': 'WordPress Site',
            'description': 'Main WordPress reservation source'
        }
    )

    # 2. Normalize payload
    result = normalize_ingest_payload(data)
    if not result.is_valid:
        return Response({
            "status": "error",
            "message": "Validation failed",
            "errors": result.errors
        }, status=400)

    # 3. Upsert reservation (handles table assignment)
    sync_result = upsert_reservation(result.data, source)
    if not sync_result.ok:
        return sync_result.error_response

    return Response({
        "status": "success",
        "message": "Reservation created",
        "reservation_id": sync_result.reservation.id
    })



# ─────────────────────────────────────────────────────────────────────────────
# Layout ViewSet
# ─────────────────────────────────────────────────────────────────────────────
class LayoutViewSet(viewsets.ModelViewSet):
    queryset = Layout.objects.all()
    serializer_class = LayoutSerializer
    permission_classes = [AllowAny]
    authentication_classes = []

    filter_backends = [filters.SearchFilter, filters.OrderingFilter]
    search_fields = ['name']
    ordering = ['-created_at']

    def create(self, request, *args, **kwargs):
        name = request.data.get('name')
        image = request.FILES.get('image')
        tables_data = json.loads(request.data.get('tables', '[]'))

        if not name or not image:
            return error_response(code="MISSING_FIELDS", message="Name and Image are required", status=400)

        from django.core.files.storage import default_storage
        file_path = default_storage.save(f"layouts/{image.name}", image)
        image_url = default_storage.url(file_path)

        with transaction.atomic():
            layout = Layout.objects.create(name=name, image=image_url)
            for i, item in enumerate(tables_data):
                Table.objects.create(
                    layout=layout,
                    label=f"T-{i+1}",
                    pos_x=item.get('x', 0),
                    pos_y=item.get('y', 0),
                    width=item.get('width', 5),
                    height=item.get('height', 5),
                    shape=item.get('shape', 'round'),
                    seats=item.get('seats', 2)
                )

            return success_response({'layout_id': layout.id}, status=status.HTTP_201_CREATED)

    @action(detail=True, methods=['post'])
    def activate(self, request, pk=None):
        layout = self.get_object()
        layout.is_active = True
        layout.save()
        return success_response({'detail': f"Layout '{layout.name}' activated."})

    @action(detail=False, methods=['get'])
    def active(self, request):
        layout = Layout.objects.filter(is_active=True).first()
        if not layout:
            return error_response(code="NOT_FOUND", message="No active layout found.", status=404)
        return Response(self.get_serializer(layout).data)


# ─────────────────────────────────────────────────────────────────────────────
# Table ViewSet
# ─────────────────────────────────────────────────────────────────────────────
class TableViewSet(viewsets.ModelViewSet):
    queryset = Table.objects.select_related('layout').all()
    serializer_class = TableSerializer
    permission_classes = [AllowAny]
    authentication_classes = []
    filter_backends = [DjangoFilterBackend, filters.SearchFilter, filters.OrderingFilter]
    filterset_fields = ['status', 'layout']
    search_fields = ['label']
    ordering = ['label']

    @action(detail=False, methods=['post'])
    def bulk_create(self, request):
        tables_data = request.data.get('tables', [])
        layout_id = request.data.get('layout_id')
        
        if not layout_id or not tables_data:
            return error_response(code="INVALID_DATA", message="Missing layout_id or tables", status=400)

        layout = Layout.objects.get(pk=layout_id)
        if request.data.get('name'):
            layout.name = request.data.get('name')
            layout.save(update_fields=['name'])

        for item in tables_data:
            Table.objects.create(
                layout=layout,
                label=item.get('label', 'T'),
                pos_x=item.get('x', 0), pos_y=item.get('y', 0),
                width=item.get('width', 5), height=item.get('height', 5),
                shape=item.get('shape', 'round'), seats=item.get('seats', 2)
            )

        return success_response({'count': len(tables_data)}, status=status.HTTP_201_CREATED)

    @action(detail=True, methods=['patch'])
    def position(self, request, pk=None):
        table = self.get_object()
        serializer = TablePositionSerializer(table, data=request.data, partial=True)
        serializer.is_valid(raise_exception=True)
        serializer.save()
        return Response(serializer.data)

    @action(detail=False, methods=['patch'])
    def bulk_position(self, request):
        if not isinstance(request.data, list):
            return error_response(code="INVALID_FORMAT", message="Expected list of positions", status=400)

        for item in request.data:
            Table.objects.filter(pk=item.get('id')).update(
                pos_x=item.get('pos_x'), pos_y=item.get('pos_y'),
                width=item.get('width'), height=item.get('height')
            )
        return success_response({'status': 'updated'})

    @action(detail=False, methods=['get'])
    def available(self, request):
        query_serializer = AvailabilityQuerySerializer(data=request.query_params)
        query_serializer.is_valid(raise_exception=True)
        p = query_serializer.validated_data

        booked_ids = Reservation.objects.filter(
            date=p['date'], start_time=p['start_time'],
            status__in=['pending', 'confirmed', 'seated']
        ).values_list('table_id', flat=True)

        available = Table.objects.filter(
            seats__gte=p['party_size']
        ).exclude(id__in=booked_ids).select_related('layout')

        return Response({
            'count': available.count(),
            'tables': TableSerializer(available, many=True, context={'request': request}).data
        })


# ─────────────────────────────────────────────────────────────────────────────
# Reservation ViewSet
# ─────────────────────────────────────────────────────────────────────────────
class ReservationViewSet(viewsets.ModelViewSet):
    filter_backends = [DjangoFilterBackend, filters.SearchFilter, filters.OrderingFilter]
    filterset_fields = ['status', 'date', 'table__layout']
    search_fields = ['client__first_name', 'client__last_name', 'client__email', 'table__label']
    ordering = ['date', 'start_time']

    def get_permissions(self):
        """
        Split permissions by action:
        - ingest: API Key required
        - list/retrieve: AllowAny (Local Dev)
        - others: Dashboard user (Session) required
        """
        if self.action in ['create', 'ingest']:
            return [IsIntegrationPartner()]
        if self.action in ['list', 'retrieve', 'status']:
            return [AllowAny()]

        return [IsDashboardUser()]


    def get_queryset(self):
        return Reservation.objects.select_related('client', 'table', 'table__layout', 'integration_source').all()

    def get_serializer_class(self):
        if self.action in ('create', 'update', 'partial_update'):
            return ReservationWriteSerializer
        return ReservationReadSerializer

    def create(self, request, *args, **kwargs):
        """
        Redirect to ingest logic if authenticated via API Key.
        Otherwise, fall back to standard ModelViewSet creation.
        """
        if getattr(request, 'integration_source', None):
            return self.ingest(request)
        return super().create(request, *args, **kwargs)

    @action(detail=False, methods=['post'])
    def ingest(self, request):

        logger.debug(f"Ingest payload: {request.data}")
        serializer = IngestSerializer(data=request.data)

        if not serializer.is_valid():
            logger.warning(f"Ingest bad request: {serializer.errors}")
            return error_response(code="BAD_REQUEST", message="Invalid payload", details=serializer.errors)

        result = normalize_ingest_payload(serializer.validated_data)
        if not result.is_valid:
            logger.warning(f"Normalization failed: {result.errors}")
            return error_response(code="NORMALIZATION_ERROR", message="Normalization failed", details=result.errors)

        sync_result = upsert_reservation(result.data, request.integration_source)
        if not sync_result.ok:
            logger.error(f"Sync failed: {sync_result.error_response.data}")
            return sync_result.error_response


        return success_response(
            data=ReservationReadSerializer(sync_result.reservation).data,
            status=status.HTTP_201_CREATED if sync_result.created else status.HTTP_200_OK
        )


    @action(detail=True, methods=['patch'])
    def status(self, request, pk=None):
        reservation = self.get_object()
        new_status = request.data.get('status')
        if new_status not in dict(Reservation.Status.choices):
            return error_response(code="INVALID_STATUS", message="Invalid status")
        
        reservation.status = new_status
        reservation.save(update_fields=['status', 'updated_at'])
        return success_response(ReservationReadSerializer(reservation).data)


# ─────────────────────────────────────────────────────────────────────────────
# Page Views
# ─────────────────────────────────────────────────────────────────────────────
from django.contrib.auth.decorators import login_required

@login_required
@ensure_csrf_cookie
def dashboard(request):
    return render(request, 'reservations/dashboard.html')

@login_required
def reservations_view(request):
    return render(request, 'reservations/reservations.html')

@login_required
@ensure_csrf_cookie
def floor_plan(request):
    return render(request, 'reservations/floor_plan.html')

@login_required
@ensure_csrf_cookie
def ai_detection_view(request):
    return render(request, 'reservations/ai_detection.html')


