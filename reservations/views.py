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
from django.http import HttpResponse, JsonResponse
from django.views.decorators.http import require_GET
from django.shortcuts import render, redirect
from django.utils import timezone
from django.conf import settings
from django.contrib.auth import login
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.decorators import login_required
from django.views.decorators.csrf import ensure_csrf_cookie, csrf_exempt
from django_filters.rest_framework import DjangoFilterBackend
from rest_framework import viewsets, status, filters, permissions
from rest_framework.decorators import action, api_view, authentication_classes, permission_classes
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.pagination import PageNumberPagination

from .models import Layout, Table, Client, Reservation, IntegrationSource, Pack, PackCategory, Category, Blueprint, Venue, Product, ProductCategory
from .permissions import IsIntegrationPartner, IsDashboardUser
# AI detection is imported inside functions to prevent startup crashes if dependencies are missing.
from .services.normalization import normalize_ingest_payload
from .services.sync import upsert_reservation
from .services.response import success_response, error_response
from django.db.models.functions import ExtractHour
from .serializers import (
    LayoutSerializer,
    TableSerializer,
    TablePositionSerializer,
    ClientSerializer,
    ReservationReadSerializer,
    ReservationWriteSerializer,
    AvailabilityQuerySerializer,
    IngestSerializer,
    BlueprintSerializer,
    PackSerializer,
    PackCategorySerializer,
    CategorySerializer,
    TableWithPacksSerializer,
    ProductSerializer,
    ProductCategorySerializer,
)


# ─────────────────────────────────────────────────────────────────────────────
# AI Detection Endpoint
# ─────────────────────────────────────────────────────────────────────────────
@api_view(['POST'])
@permission_classes([AllowAny])
@authentication_classes([])
def detect_tables(request):
    """
    Disabled fallback.
    """
    return HttpResponse("disabled", status=403)


@api_view(['DELETE'])
@permission_classes([AllowAny])
@authentication_classes([])
def delete_layout(request, id):
    """
    Delete a Layout and its associated tables.
    """
    try:
        layout = Layout.objects.get(id=id)
        layout.delete()
        return Response({"success": True})
    except Layout.DoesNotExist:
        return Response({"error": "Not found"}, status=404)

# ─────────────────────────────────────────────────────────────────────────────
# Dashboard Stats API
# ─────────────────────────────────────────────────────────────────────────────
@api_view(['GET'])
@permission_classes([AllowAny])
@authentication_classes([])
def dashboard_stats(request):
    """
    Production-ready dashboard overview API.
    Features: Today reservations count, Occupancy rate, Upcoming reservations, Covers.
    Optimized with server-side caching and no N+1 queries.
    """
    from django.core.cache import cache
    cache_key = "dashboard_stats_v1"
    cached_data = cache.get(cache_key)
    if cached_data:
        return Response(cached_data)

    from django.db.models import Sum, Count
    
    today = timezone.localdate()
    current_time = timezone.localtime().time()
    
    # 1. Total active tables
    total_tables = Table.objects.exclude(status='inactive').count()
    
    # 2. Base QuerySet for today's active reservations
    active_res = Reservation.objects.filter(
        date=today, 
        status__in=['pending', 'confirmed', 'seated']
    )
    
    # 3. Aggregations
    stats = active_res.aggregate(
        covers=Sum('party_size'),
        res_count=Count('id')
    )
    covers_today = stats['covers'] or 0
    reservations_today = stats['res_count']
    
    # 4. Occupancy Rate
    occupied_count = active_res.values('table_id').distinct().count()
    occupancy_rate = round((occupied_count / total_tables * 100), 1) if total_tables > 0 else 0

    # 5. Upcoming Reservations (Next 10)
    upcoming_qs = active_res.filter(
        start_time__gte=current_time
    ).select_related('client', 'table').order_by('start_time')[:10]
    
    upcoming_reservations = []
    for r in upcoming_qs:
        first = r.client.first_name[0].upper() if r.client.first_name else ""
        last = r.client.last_name[0].upper() if r.client.last_name else ""
        
        upcoming_reservations.append({
            'id': r.id,
            'guest_name': r.client.full_name,
            'initials': f"{first}{last}",
            'party_size': r.party_size,
            'table_label': r.table.label if r.table else "N/A",
            'time': r.start_time.strftime('%H:%M'),
            'status': r.status,
        })

    data = {
        'today_reservations_count': reservations_today,
        'covers': covers_today,
        'occupancy_rate': occupancy_rate,
        'upcoming_reservations': upcoming_reservations,
        'total_tables': total_tables,
        'occupied_tables': occupied_count,
        'available_tables': total_tables - occupied_count,
        'timestamp': timezone.now().isoformat()
    }
    
    cache.set(cache_key, data, 15) # 15s cache
    return Response(data)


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
    api_key = (
        request.headers.get("X-Api-Key")
        or request.data.get("api_key")
        or request.query_params.get("api_key")
    )
    from decouple import config
    api_keys = [k.strip() for k in config('API_KEYS', default='').split(',') if k.strip()]

    # Accept either private integration API keys (API_KEYS env)
    # or venue public keys used by the website widget.
    is_env_key = bool(api_key and api_key in api_keys)
    is_venue_public_key = bool(api_key and Venue.objects.filter(public_key=api_key.strip()).exists())

    if not api_key or (not is_env_key and not is_venue_public_key):
        # Local fallback: allow localhost website testing even when
        # the integration cannot send API keys reliably.
        remote_addr = request.META.get("REMOTE_ADDR")
        is_local_request = remote_addr in {"127.0.0.1", "::1"}
        if settings.DEBUG or is_local_request:
            default_venue = Venue.objects.first()
            if not default_venue:
                return Response({"error": "Unauthorized"}, status=401)
            api_key = default_venue.public_key
            is_venue_public_key = True
        else:
            return Response({"error": "Unauthorized"}, status=401)

    data = request.data.copy()
    # Accept common website field aliases.
    if not data.get("special_requests") and data.get("notes"):
        data["special_requests"] = data.get("notes")
    if not data.get("time") and data.get("reservation_time"):
        data["time"] = data.get("reservation_time")
    if not data.get("date") and data.get("reservation_date"):
        data["date"] = data.get("reservation_date")
    if not data.get("guests") and data.get("partySize"):
        data["guests"] = data.get("partySize")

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


@login_required
def dashboard_view(request):
    """
    Renders the beautiful Insights & Statistics dashboard.
    """
    return render(request, 'reservations/dashboard.html')


# ─────────────────────────────────────────────────────────────────────────────
# Analytics API
# ─────────────────────────────────────────────────────────────────────────────
@api_view(['GET'])
@permission_classes([AllowAny])
@authentication_classes([])
def analytics_dashboard(request):
    """
    Returns aggregated analytics for the restaurant:
    - Daily & Monthly stats
    - Peak hours
    - Table utilization
    - API & AI action logs
    """
    from django.db.models import Count, Sum
    from .models import AIDetection, WebhookDelivery
    
    today = timezone.localdate()
    current_month = today.replace(day=1)
    
    # 1. Daily and Monthly stats
    valid_statuses = ['pending', 'confirmed', 'seated', 'completed']
    
    daily_stats = Reservation.objects.filter(
        date=today, status__in=valid_statuses
    ).aggregate(
        total_reservations=Count('id'),
        total_covers=Sum('party_size')
    )
    
    monthly_stats = Reservation.objects.filter(
        date__gte=current_month, status__in=valid_statuses
    ).aggregate(
        total_reservations=Count('id'),
        total_covers=Sum('party_size')
    )

    # 2. Peak hours detection
    peak_hours = Reservation.objects.filter(
        date__gte=current_month, status__in=valid_statuses
    ).annotate(
        hour=ExtractHour('start_time')
    ).values('hour').annotate(
        count=Count('id')
    ).order_by('-count')[:5]

    # 3. Table utilization
    table_utilization = Reservation.objects.filter(
        date__gte=current_month, status__in=valid_statuses
    ).values('table__label').annotate(
        count=Count('id'),
        revenue=Sum('total_price')
    ).order_by('-count')[:10]

    # 4. Table Revenue
    table_revenue = Reservation.objects.filter(
        date__gte=current_month, status__in=valid_statuses
    ).values('table__label').annotate(
        revenue=Sum('total_price')
    ).order_by('-revenue')[:10]

    # 4. Logs for API and AI actions
    ai_logs = AIDetection.objects.order_by('-created_at').values(
        'id', 'mode', 'table_count', 'processing_time_ms', 'created_at'
    )[:10]
    
    api_logs = WebhookDelivery.objects.order_by('-sent_at').values(
        'id', 'event_type', 'result', 'status_code', 'latency_ms', 'sent_at'
    )[:10]

    return Response({
        'daily_stats': {
            'reservations': daily_stats['total_reservations'] or 0,
            'covers': daily_stats['total_covers'] or 0,
        },
        'monthly_stats': {
            'reservations': monthly_stats['total_reservations'] or 0,
            'covers': monthly_stats['total_covers'] or 0,
        },
        'peak_hours': list(peak_hours),
        'table_utilization': list(table_utilization),
        'table_revenue': list(table_revenue),
        'logs': {
            'ai_actions': list(ai_logs),
            'api_actions': list(api_logs),
        }
    })

# ─────────────────────────────────────────────────────────────────────────────
# Blueprint ViewSet
# ─────────────────────────────────────────────────────────────────────────────
class BlueprintViewSet(viewsets.ModelViewSet):
    queryset = Blueprint.objects.select_related('layout').prefetch_related('layout__tables').all()
    serializer_class = BlueprintSerializer
    permission_classes = [AllowAny]
    authentication_classes = []


# ─────────────────────────────────────────────────────────────────────────────
# Layout ViewSet
# ─────────────────────────────────────────────────────────────────────────────
class LayoutViewSet(viewsets.ModelViewSet):
    serializer_class = LayoutSerializer
    permission_classes = [AllowAny]
    authentication_classes = []

    filter_backends = [filters.SearchFilter, filters.OrderingFilter]
    search_fields = ['name']
    ordering = ['-created_at']

    def get_queryset(self):
        return Layout.objects.prefetch_related('tables').exclude(name__icontains="Vision Draft").all()

    def create(self, request, *args, **kwargs):
        """
        API endpoint for saving AI Blueprint layouts.
        Handles image upload, Layout creation, Table generation, and Blueprint record.
        """
        try:
            print("[PIPELINE] Saving new layout blueprint...")
            name = request.data.get("name")
            image = request.FILES.get("image")
            tables_raw = request.data.get("tables", "[]")
            tables = json.loads(tables_raw) if isinstance(tables_raw, str) else tables_raw
            
            if not name or not image:
                return Response({"error": "Name and Image are required", "status": "error"}, status=400)

            with transaction.atomic():
                # Get the first venue (default)
                venue = Venue.objects.first()
                
                # 1. Create Layout - Set is_active=True so it automatically replaces the old active layout
                layout = Layout.objects.create(name=name, image=image, venue=venue, is_active=True)
                
                # 2. Create Table objects
                for t in tables:
                    shape = t.get("shape", "round").lower()
                    if shape == 'rectangular': shape = 'rectangle'
                        
                    Table.objects.create(
                        layout=layout,
                        label=t.get("label", f"T-{t.get('id', '')}"),
                        pos_x=t.get("x", t.get("pos_x", 0)),
                        pos_y=t.get("y", t.get("pos_y", 0)),
                        width=t.get("width", 5),
                        height=t.get("height", 5),
                        shape=shape,
                        seats=t.get("seats", 4),
                        confidence=t.get("confidence", 1.0)
                    )
                
                # 3. Create technical Blueprint record
                Blueprint.objects.create(
                    layout=layout,
                    data={"tables": tables}
                )
            
            print(f"[PIPELINE] Blueprint saved successfully. Layout ID: {layout.id}")
            return Response({
                "status": "success",
                "success": True,
                "layout_id": layout.id
            }, status=201)
            
        except Exception as e:
            print(f"[PIPELINE] SAVE ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            return Response({"error": str(e), "status": "error"}, status=500)

    @action(detail=True, methods=['post'])
    def activate(self, request, pk=None):
        """
        Activates the specified layout and deactivates all others.
        Handled atomically to ensure only one layout is active.
        """
        layout = self.get_object()
        
        # Atomic switch handled by model's save method, 
        # but we use transaction.atomic here for API consistency.
        with transaction.atomic():
            layout.is_active = True
            layout.save()
            
            # Ensure cache is invalidated for the active endpoint
            from django.core.cache import cache
            cache.delete("active_layout_v1")
            
        serializer = self.get_serializer(layout)
        return Response({
            'status': 'success',
            'message': f"Layout '{layout.name}' is now active.",
            'layout': serializer.data
        })

    @action(detail=True, methods=['get'], url_path='tables-with-packs')
    def tables_with_packs(self, request, pk=None):
        """
        Get all tables for a layout with their associated packs.
        Used by the Floor Preview page.
        """
        layout = self.get_object()
        tables = layout.tables.all().prefetch_related('packs')
        serializer = TableWithPacksSerializer(tables, many=True)
        return Response(serializer.data)

    @action(detail=False, methods=['get'])
    def active(self):
        """
        Returns the currently active layout including its tables.
        Optimized with prefetch_related and caching for high-frequency requests.
        """
        from django.core.cache import cache
        cache_key = "active_layout_v1"
        data = cache.get(cache_key)
        
        if not data:
            layout = Layout.objects.prefetch_related('tables', 'tables__packs').filter(is_active=True).first()
            if layout:
                data = self.get_serializer(layout).data
                cache.set(cache_key, data, 60 * 5) # Cache for 5 minutes
        
        if not data:
            return Response({
                'status': 'error',
                'message': 'No active layout found.'
            }, status=status.HTTP_404_NOT_FOUND)
            
        return Response(data)


class BlueprintViewSet(viewsets.ModelViewSet):
    """
    ViewSet for managing Floor Plan Blueprints.
    """
    serializer_class = BlueprintSerializer
    permission_classes = [AllowAny]

    def get_queryset(self):
        return Blueprint.objects.select_related('layout').prefetch_related('layout__tables').exclude(layout__name__icontains="Vision Draft").all()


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

    @action(detail=True, methods=['get'])
    def with_packs(self, request, pk=None):
        table = self.get_object()
        serializer = TableWithPacksSerializer(table)
        return Response(serializer.data)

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

        # Optimize: Single DB hit to fetch and single hit to update
        ids = [item.get('id') for item in request.data if item.get('id')]
        tables = Table.objects.filter(id__in=ids)
        table_map = {t.id: t for t in tables}
        
        tables_to_update = []
        for item in request.data:
            t = table_map.get(item.get('id'))
            if t:
                t.pos_x = item.get('pos_x', t.pos_x)
                t.pos_y = item.get('pos_y', t.pos_y)
                t.width = item.get('width', t.width)
                t.height = item.get('height', t.height)
                tables_to_update.append(t)
                
        if tables_to_update:
            Table.objects.bulk_update(tables_to_update, ['pos_x', 'pos_y', 'width', 'height'])
            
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

    @action(detail=False, methods=['get'], url_path='floor-plan/(?P<category_id>\d+)')
    def floor_plan(self, request, category_id=None):
        """Returns tables for a specific category for visual floor plan rendering."""
        tables = Table.objects.filter(category_id=category_id).select_related('layout')
        serializer = TableSerializer(tables, many=True, context={'request': request})
        return Response({
            'tables': serializer.data
        })

    @action(detail=True, methods=['get'])
    def packs(self, request, pk=None):
        """Returns active packs available for this specific table."""
        table = self.get_object()
        active_packs = table.packs.filter(is_active=True).select_related('category')
        serializer = PackSerializer(active_packs, many=True, context={'request': request})
        return Response(serializer.data)


# ─────────────────────────────────────────────────────────────────────────────
# Reservation ViewSet
# ─────────────────────────────────────────────────────────────────────────────
class StandardResultsSetPagination(PageNumberPagination):
    page_size = 20
    page_size_query_param = 'page_size'
    max_page_size = 100

class ReservationViewSet(viewsets.ModelViewSet):
    pagination_class = StandardResultsSetPagination
    filter_backends = [DjangoFilterBackend, filters.SearchFilter, filters.OrderingFilter]
    filterset_fields = ['date', 'table', 'table__layout']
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
        qs = Reservation.objects.select_related('client', 'table', 'table__layout', 'integration_source').all()

        # Accept both status=confirmed and status=pending,confirmed,seated
        # because the live dashboard requests comma-separated statuses.
        status_param = self.request.query_params.get('status')
        if status_param:
            statuses = [s.strip() for s in status_param.split(',') if s.strip()]
            if len(statuses) == 1:
                qs = qs.filter(status=statuses[0])
            elif statuses:
                qs = qs.filter(status__in=statuses)

        return qs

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
        from .serializers import StatusUpdateSerializer
        reservation = self.get_object()
        serializer = StatusUpdateSerializer(data=request.data)
        
        if not serializer.is_valid():
            return error_response(code="INVALID_STATUS", message="Invalid status", details=serializer.errors)
            
        reservation.status = serializer.validated_data['status']
        reservation.save(update_fields=['status', 'updated_at'])
        return success_response(ReservationReadSerializer(reservation).data)



# ─────────────────────────────────────────────────────────────────────────────
# Packs & Add-ons ViewSets
# ─────────────────────────────────────────────────────────────────────────────

class PackCategoryViewSet(viewsets.ModelViewSet):
    queryset = PackCategory.objects.all()
    serializer_class = PackCategorySerializer
    permission_classes = [AllowAny]

class CategoryViewSet(viewsets.ModelViewSet):
    queryset = Category.objects.all()
    serializer_class = CategorySerializer
    permission_classes = [AllowAny]

class ProductCategoryViewSet(viewsets.ModelViewSet):
    queryset = ProductCategory.objects.all()
    serializer_class = ProductCategorySerializer
    permission_classes = [AllowAny]

class ProductViewSet(viewsets.ModelViewSet):
    queryset = Product.objects.select_related('category').all()
    serializer_class = ProductSerializer
    permission_classes = [AllowAny]
    filter_backends = [DjangoFilterBackend, filters.SearchFilter, filters.OrderingFilter]
    filterset_fields = ['category', 'is_active']
    search_fields = ['name', 'description']
    ordering = ['name']

class PackViewSet(viewsets.ModelViewSet):
    # Fix #4: Added select_related('layout__layout') so PackSerializer can access
    # blueprint → layout → name in a single JOIN instead of one extra query per pack.
    # Also removed the unused 'items' prefetch (self-M2M was removed from the model).
    queryset = Pack.objects.select_related('category', 'layout', 'layout__layout').prefetch_related('tables', 'products').all()
    serializer_class = PackSerializer
    filter_backends = [DjangoFilterBackend, filters.SearchFilter, filters.OrderingFilter]
    filterset_fields = ['category', 'is_active', 'badge']
    search_fields = ['name', 'description']
    ordering_fields = ['price', 'bookings_count', 'revenue_generated', 'created_at']

    # ROOT CAUSE FIX: The global DRF pagination (PAGE_SIZE=20) was silently cutting the
    # response to 20 packs. With 61 packs in the DB the frontend only ever received the
    # first page, so its local `allPacks` state was permanently incomplete.
    # For a management UI where the frontend handles its own display pagination,
    # the API must return every pack in a single flat array.
    pagination_class = None

    # Fix #3 (revised): The global DEFAULT_PERMISSION_CLASSES is
    # IsAuthenticatedOrReadOnly, which already blocks unauthenticated writes.
    # We use IsDashboardUser (session-aware) explicitly for write actions and
    # AllowAny for reads — this matches the project's auth pattern perfectly
    # without triggering DRF's CSRF re-validation conflict.
    def get_permissions(self):
        if self.action in ('list', 'retrieve', 'metadata'):
            return [AllowAny()]
        # IsDashboardUser checks request.user.is_authenticated — same session
        # that the @login_required decorator already validated on the page view.
        return [IsDashboardUser()]

    @action(detail=True, methods=['post'])
    def toggle(self, request, pk=None):
        pack = self.get_object()
        pack.is_active = not pack.is_active
        pack.save(update_fields=['is_active'])
        return Response({'status': 'success', 'is_active': pack.is_active})

# ─────────────────────────────────────────────────────────────────────────────
# Page Views
# ─────────────────────────────────────────────────────────────────────────────

@login_required
@ensure_csrf_cookie
def packs_view(request):
    return render(request, 'reservations/packs.html')

@login_required

@login_required
def reservations_view(request):
    return render(request, 'reservations/reservations.html')

@login_required
@ensure_csrf_cookie
def floor_plan(request):
    return render(request, 'reservations/floor_plan.html')

@login_required
@ensure_csrf_cookie
def ai_blueprint(request):
    """
    Renders the AI Blueprint floor plan page.
    """
    return render(request, 'reservations/ai_blueprint.html')


@csrf_exempt
def detect_tables(request):
    """
    API endpoint for AI table detection.
    Wraps the core detection service with robust error handling and JSON responses.
    """
    if request.method != "POST":
        return JsonResponse({"status": "error", "message": "POST required"}, status=400)
    
    try:
        print("[PIPELINE] Incoming detection request")
        image_file = request.FILES.get('image')
        if not image_file:
            print("[PIPELINE] Error: No image provided")
            return JsonResponse({"status": "error", "message": "No image uploaded"}, status=400)
        
        # Call the detection service (Sync for now as runserver is single-threaded usually)
        from .services.ai_detection import detect_tables_from_image
        result = detect_tables_from_image(image_file)
        
        # Ensure frontend compatibility fields
        result["status"] = "ok"
        result["count"] = len(result.get("tables", []))
        
        print(f"[PIPELINE] Detection successful: {result['count']} tables found")
        return JsonResponse(result)
        
    except Exception as e:
        import traceback
        print(f"[PIPELINE] CRITICAL ERROR: {str(e)}")
        traceback.print_exc()
        return JsonResponse({
            "status": "error",
            "message": str(e),
            "error": "Internal Server Error during detection"
        }, status=500)

@login_required
def products_view(request, id=None):
    return render(request, 'reservations/product.html')

@require_GET
def table_details(request, id):
    """Returns the primary pack and product details for a table."""
    from .models import Table
    try:
        table = Table.objects.get(pk=id)
        # Get the first active pack linked to this table
        pack = table.packs.filter(is_active=True).first()
        
        pack_data = None
        total_price = 0
        
        if pack:
            products = pack.products.all()
            products_list = []
            for p in products:
                products_list.append({
                    "id": p.id,
                    "name": p.name, 
                    "price": float(p.price),
                    "image": request.build_absolute_uri(p.image.url) if p.image else None
                })
            products_total = sum(float(p.price) for p in products)
            
            pack_data = {
                "id": pack.id,
                "name": pack.name,
                "price": float(pack.price),
                "products": products_list
            }
            total_price = float(pack.price)
            
        return JsonResponse({
            "table": table.label,
            "pack": pack_data,
            "total_price": total_price
        })
    except Table.DoesNotExist:
        return JsonResponse({"error": "Table not found"}, status=404)


def register(request):
    """
    Handles user registration using Django's built-in UserCreationForm.
    Redirects to the dashboard upon successful registration.
    """
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            return redirect('dashboard')
    else:
        form = UserCreationForm()
    
    # Simplify help texts for a cleaner UI
    if 'username' in form.fields:
        form.fields['username'].help_text = "Required. 150 characters or fewer. Letters, digits and @/./+/-/_ only."
    if 'password1' in form.fields:
        form.fields['password1'].help_text = "Must be at least 8 characters and not too simple."
    
    return render(request, 'registration/register.html', {'form': form})

        