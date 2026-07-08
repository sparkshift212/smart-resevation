from django.http import JsonResponse
import logging

logger = logging.getLogger('django')

class ApiExceptionMiddleware:
    """
    Middleware to catch all exceptions and return a JSON response 
    for paths starting with /api/. This prevents Django from returning 
    HTML error pages to JSON-expecting frontends.
    """
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        response = self.get_response(request)
        return response

    def process_exception(self, request, exception):
        if request.path.startswith('/api/'):
            logger.exception(f"Unhandled API Exception at {request.path}")
            
            # Extract basic error info
            error_message = str(exception) or "An internal server error occurred."
            
            return JsonResponse({
                "status": "error",
                "error": "InternalServerError",
                "message": error_message,
                "path": request.path
            }, status=500)
        return None
