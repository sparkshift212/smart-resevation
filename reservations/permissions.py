from rest_framework.permissions import BasePermission

class IsIntegrationPartner(BasePermission):
    """Requires a source-aware API Key (X-Api-Key header)."""
    def has_permission(self, request, view):
        return getattr(request, 'integration_source', None) is not None

class IsDashboardUser(BasePermission):
    """Requires an authenticated session (Staff or admin)."""
    def has_permission(self, request, view):
        return bool(request.user and request.user.is_authenticated)
