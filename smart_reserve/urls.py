"""Root URL configuration for smart_reserve."""

from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static
from django.views.generic import RedirectView

from reservations import views
from reservations import views_sync

urlpatterns = [
    path('', RedirectView.as_view(url='/dashboard/', permanent=False), name='index'),
    path('admin/', admin.site.urls),
    path('api/', include('reservations.urls')),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('reservations/', views.reservations_view, name='reservations'),
    path('floor-plan/', views.floor_plan, name='floor_plan'),
    path('ai-detection/', views.ai_detection_view, name='ai_detection'),

    # ── Website Sync ──────────────────────────────────────────────────────────
    path('website-sync/', views_sync.website_sync_view, name='website_sync'),
    path('website-sync/save/', views_sync.save_sync_config, name='sync_save'),
    path('website-sync/test-webhook/', views_sync.test_webhook, name='sync_test_webhook'),
    path('website-sync/reveal-key/', views_sync.reveal_key, name='sync_reveal_key'),
    path('website-sync/regenerate-keys/', views_sync.regenerate_keys, name='sync_regenerate_keys'),
]

from django.urls import re_path
from django.views.static import serve
import os

urlpatterns += [
    re_path(r'^media/(?P<path>.*)$', serve, {'document_root': settings.MEDIA_ROOT}),
    re_path(r'^static/(?P<path>.*)$', serve, {'document_root': settings.STATIC_ROOT}),
]
