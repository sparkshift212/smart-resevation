"""Root URL configuration for smart_reserve."""

from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static


from reservations import views
from reservations import views_sync
from reservations import views_widget
from django.views.generic import TemplateView
from django.contrib.auth import views as auth_views

urlpatterns = [
    path('', views.dashboard_view, name='index'),
    path('login/', auth_views.LoginView.as_view(template_name='registration/login.html'), name='login'),
    path('register/', views.register, name='register'),
    path('logout/', auth_views.LogoutView.as_view(), name='logout'),
    path('admin/', admin.site.urls),
    path('api/', include('reservations.urls')),
    path('dashboard/', views.dashboard_view, name='dashboard'),
    path('reservations/', views.reservations_view, name='reservations'),
    path('floor-plan/', views.floor_plan, name='floor_plan'),
    path('ai-blueprint/', views.ai_blueprint, name='ai_blueprint'),
    path('packs/', views.packs_view, name='packs'),
    path('products/', views.products_view, name='products'),

    # ── Website Sync ──────────────────────────────────────────────────────────
    path('website-sync/', views_sync.website_sync_view, name='website_sync'),
    path('website-sync/save/', views_sync.save_sync_config, name='sync_save'),
    path('website-sync/test-webhook/', views_sync.test_webhook, name='sync_test_webhook'),
    path('website-sync/reveal-key/', views_sync.reveal_key, name='sync_reveal_key'),
    path('website-sync/regenerate-keys/', views_sync.regenerate_keys, name='sync_regenerate_keys'),

    # ── Widget API ────────────────────────────────────────────────────────────
    path('widget/config/', views_widget.public_config, name='widget_config'),
    path('widget/layouts/', views_widget.public_layouts, name='widget_layouts'),
    path('api/public/layouts/', views_widget.public_layouts, name='public_layouts'),
    path('api/public/layout/<int:layout_id>/', views_widget.public_layout, name='public_layout_detail'),
    path('api/public/layout/', views_widget.public_layout, name='public_layout'),
    path('api/public/packs/', views_widget.public_packs, name='public_packs'),
    path('api/public/products/', views_widget.public_products, name='public_products'),
    path('api/public/reserve/', views_widget.public_reserve, name='public_reserve'),
    path('api/public/mobile-reserve/', views_widget.mobile_reserve, name='mobile_reserve'),
    path('api/public/config/', views_widget.public_config, name='public_config_api'),
    path('booking-widget.js', views_widget.booking_widget, name='booking_widget'),
]

from django.urls import re_path
from django.views.static import serve
import os

urlpatterns += [
    re_path(r'^media/(?P<path>.*)$', serve, {'document_root': settings.MEDIA_ROOT}),
    re_path(r'^static/(?P<path>.*)$', serve, {'document_root': settings.STATIC_ROOT}),
]
