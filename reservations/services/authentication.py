"""
Source-aware API-key authentication backend for Smart Reserve integrations.

Each IntegrationSource stores a *hashed* API key (SHA-256). External systems
send their raw key in the ``X-Api-Key`` header.  This backend:

1. Hashes the incoming key.
2. Looks up the matching IntegrationSource.
3. Attaches ``request.integration_source`` so downstream code knows
   *which* partner sent the request.

The backend deliberately does NOT return a Django ``User`` — integration
traffic is identity-less from Django's auth perspective.  View-level
permissions check ``request.integration_source`` instead.

Keeping authentication isolated here makes it straightforward to add
OAuth or HMAC-based auth later without touching views.
"""

import hashlib
import logging

from rest_framework.authentication import BaseAuthentication
from rest_framework.exceptions import AuthenticationFailed

logger = logging.getLogger("integration")


def hash_api_key(raw_key: str) -> str:
    """Return the SHA-256 hex-digest of *raw_key*."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class IntegrationKeyAuthentication(BaseAuthentication):
    """DRF authentication backend that resolves X-Api-Key → IntegrationSource.

    On success, returns ``(None, integration_source)`` — the first element
    is the Django user (``None`` because integrations are user-less) and the
    second is the ``IntegrationSource`` instance stored as ``request.auth``.

    We also monkey-patch ``request.integration_source`` for convenience.
    """

    keyword = "X-Api-Key"

    def authenticate(self, request):
        # 1. Try X-Api-Key (Legacy/Internal)
        raw_key = request.headers.get("X-Api-Key") or request.META.get("HTTP_X_API_KEY")
        
        # 2. Try Authorization: Bearer (Standard for external integrations)
        if not raw_key:
            auth_header = request.headers.get("Authorization") or request.META.get("HTTP_AUTHORIZATION", "")
            if auth_header.startswith("Bearer "):
                raw_key = auth_header.split(" ")[1]

        if not raw_key:
            return None  # let other backends try

        hashed = hash_api_key(raw_key)

        # Lazy import to avoid circular import at module load time.
        from reservations.models import IntegrationSource

        # 3. Check official WebsiteSyncConfig
        from reservations.models_sync import WebsiteSyncConfig
        config = WebsiteSyncConfig.get_singleton()
        if raw_key == config.public_key or raw_key == config.secret_key:
            # We treat the official website as a virtual source
            # or we look for an IntegrationSource named "Official Website"
            source, _ = IntegrationSource.objects.get_or_create(
                name="Official Website",
                defaults={'key_hash': hashed, 'description': 'Primary website integration from Website Sync page.'}
            )
            request.integration_source = source
            return (None, source)

        try:
            source = IntegrationSource.objects.get(key_hash=hashed, is_active=True)
        except IntegrationSource.DoesNotExist:
            # Fallback for legacy keys in .env
            from decouple import config as d_config
            raw = d_config('API_KEYS', default='')
            valid_keys = {k.strip() for k in raw.split(',') if k.strip()}
            
            if raw_key in valid_keys:
                source, _ = IntegrationSource.objects.get_or_create(
                    key_hash=hashed,
                    defaults={
                        'name': f"Legacy Source ({raw_key[:8]})",
                        'description': "Automatically resolved from .env API_KEYS legacy fallback."
                    }
                )
                request.integration_source = source
                return (None, source)
            return None

        # Attach for downstream convenience.
        request.integration_source = source
        logger.info(
            "integration.auth.success",
            extra={"source_id": source.id, "source_name": source.name},
        )
        return (None, source)

    def authenticate_header(self, request):
        """Return the scheme for the WWW-Authenticate header on 401."""
        return "X-Api-Key"
