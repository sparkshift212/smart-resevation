"""URL patterns for the reservations API."""

from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import LayoutViewSet, TableViewSet, ReservationViewSet, BlueprintViewSet
from . import views

router = DefaultRouter()
router.register(r'layouts',             LayoutViewSet,           basename='layout')
router.register(r'floor-plans',         BlueprintViewSet,        basename='blueprint')
router.register(r'tables',              TableViewSet,            basename='table')
router.register(r'reservations',        ReservationViewSet,      basename='reservation')
router.register(r'pack-categories',     views.PackCategoryViewSet, basename='pack-category')
router.register(r'packs',               views.PackViewSet,       basename='pack')
router.register(r'product-categories',  views.ProductCategoryViewSet, basename='product-category')
router.register(r'products',            views.ProductViewSet,    basename='product')
router.register(r'categories',          views.CategoryViewSet,   basename='category')

app_name = 'reservations'

urlpatterns = [
    path('detect-tables/', views.detect_tables, name='detect_tables'),
    path('floor-plan/<int:id>/', views.delete_layout, name='delete_layout'),
    path('dashboard-stats/', views.dashboard_stats, name='dashboard_stats'),
    path('analytics/', views.analytics_dashboard, name='analytics_dashboard'),
    path('ingest/', views.ingest_reservation, name='ingest_reservation'),
    path('table/<int:id>/details/', views.table_details, name='table_details'),
    path('', include(router.urls)),
    path('products/', views.products_view, name='products'),
    path('products/<int:id>/', views.products_view, name='product_detail'),
]
