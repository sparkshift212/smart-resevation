"""URL patterns for the reservations API."""

from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import LayoutViewSet, TableViewSet, ReservationViewSet
from . import views

router = DefaultRouter()
router.register(r'layouts',             LayoutViewSet,           basename='layout')
router.register(r'tables',              TableViewSet,            basename='table')
router.register(r'reservations',        ReservationViewSet,      basename='reservation')

app_name = 'reservations'

urlpatterns = [
    path('detect-tables/', views.detect_tables, name='detect_tables'),
    path('dashboard-stats/', views.dashboard_stats, name='dashboard_stats'),
    path('ingest/', views.ingest_reservation, name='ingest_reservation'),
    path('', include(router.urls)),
]


