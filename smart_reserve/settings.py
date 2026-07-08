"""
Django settings for smart_reserve project.
Uses python-decouple to load secrets from .env for production safety.
"""

from pathlib import Path
from decouple import config

BASE_DIR = Path(__file__).resolve().parent.parent

# ─── Security ──────────────────────────────────────────────────────────────────
SECRET_KEY = config('SECRET_KEY', default='django-insecure-change-me-in-production')
DEBUG = config('DEBUG', default=True, cast=bool)
ALLOWED_HOSTS = config('ALLOWED_HOSTS', default='127.0.0.1,localhost').split(',')
# Build CSRF_TRUSTED_ORIGINS from ALLOWED_HOSTS + localhost
_allowed = config('ALLOWED_HOSTS', default='127.0.0.1,localhost').split(',')
CSRF_TRUSTED_ORIGINS = (
    ['http://127.0.0.1:8000', 'http://localhost:8000']
    + [f'http://{h}' for h in _allowed if h not in ('127.0.0.1', 'localhost')]
    + [f'https://{h}' for h in _allowed if h not in ('127.0.0.1', 'localhost')]
)

# Public and Secret Keys for API Validation (comma-separated from .env)
PK_KEYS = config('PK_KEYS', default='').split(',')
API_KEYS = config('API_KEYS', default='').split(',')

# ─── Applications ───────────────────────────────────────────────────────────────
INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',

    # Third-party
    'rest_framework',
    'corsheaders',
    'django_filters',

    # Local
    'reservations',
]


MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'corsheaders.middleware.CorsMiddleware',          # must be before CommonMiddleware
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
    'reservations.middleware.ApiExceptionMiddleware',
]





ROOT_URLCONF = 'smart_reserve.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [BASE_DIR / 'templates'],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

WSGI_APPLICATION = 'smart_reserve.wsgi.application'

# ─── Database (MySQL) ──────────────────────────────────────────────────────────
DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.mysql',
        'NAME': config('DB_NAME', default='smart_reserve'),
        'USER': config('DB_USER', default='root'),
        'PASSWORD': config('DB_PASSWORD', default=''),
        'HOST': config('DB_HOST', default='127.0.0.1'),
        'PORT': config('DB_PORT', default='3306'),
        'OPTIONS': {
            'init_command': "SET sql_mode='STRICT_TRANS_TABLES'",
            'charset': 'utf8mb4',
        }
    }
}

CACHES = {
    'default': {
        'BACKEND': config(
            'DJANGO_CACHE_BACKEND',
            default='django.core.cache.backends.locmem.LocMemCache',
        ),
        'LOCATION': config('DJANGO_CACHE_LOCATION', default='smart-reserve-cache'),
        'TIMEOUT': config('DJANGO_CACHE_TIMEOUT', default=300, cast=int),
    }
}

# ─── Auth ───────────────────────────────────────────────────────────────────────
AUTH_PASSWORD_VALIDATORS = [
    {'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},
    {'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator'},
    {'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator'},
    {'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator'},
]

# ─── Internationalisation ────────────────────────────────────────────────────────
LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'UTC'
USE_I18N = True
USE_TZ = True
LOGIN_URL = '/login/'
LOGIN_REDIRECT_URL = '/'
LOGOUT_REDIRECT_URL = '/login/'

# ─── Static & Media ─────────────────────────────────────────────────────────────
STATIC_URL = '/static/'
STATICFILES_DIRS = [BASE_DIR / "static"]
STATIC_ROOT = BASE_DIR / 'staticfiles'
#STATICFILES_DIRS = [BASE_DIR / 'static']

MEDIA_URL = '/media/'
MEDIA_ROOT = BASE_DIR / 'media'

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# ─── Django REST Framework ───────────────────────────────────────────────────────
REST_FRAMEWORK = {
    'DEFAULT_PERMISSION_CLASSES': [
        'rest_framework.permissions.IsAuthenticatedOrReadOnly',
    ],
    'DEFAULT_AUTHENTICATION_CLASSES': [
        'reservations.services.authentication.IntegrationKeyAuthentication',
        'rest_framework.authentication.SessionAuthentication',
        'rest_framework.authentication.BasicAuthentication',
    ],
    'DEFAULT_FILTER_BACKENDS': [
        'django_filters.rest_framework.DjangoFilterBackend',
        'rest_framework.filters.SearchFilter',
        'rest_framework.filters.OrderingFilter',
    ],
    'DEFAULT_PAGINATION_CLASS': 'rest_framework.pagination.PageNumberPagination',
    'PAGE_SIZE': 20,
}

# ─── Structured Logging ────────────────────────────────────────────────────────
LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'verbose': {
            'format': '{levelname} {asctime} {module} {process:d} {thread:d} {message}',
            'style': '{',
        },
        'simple': {
            'format': '{levelname} {message}',
            'style': '{',
        },
    },
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
            'formatter': 'simple',
        },
    },
    'loggers': {
        'integration': {
            'handlers': ['console'],
            'level': 'INFO',
            'propagate': True,
        },
    },
}

# ─── CORS (allow external systems like WordPress to call the API) ────────────────
CORS_ALLOW_ALL_ORIGINS = True

from corsheaders.defaults import default_headers
CORS_ALLOW_HEADERS = list(default_headers) + [
    "X-Api-Key",
    "Authorization",
]

# ─── Custom AI Config ────────────────────────────────────────────────────────

# ─ Model weights ────────────────────────────────────────────────────────────
# Custom best.pt trained on restaurant-tables dataset (class 0 → 'Table').
# v3.0: trained with yolov8m (higher accuracy for dark/crowded scenes)
TABLE_DETECTION_MODEL = BASE_DIR / 'ai_training' / 'weights' / 'best.pt'

# Optional FastSAM path (only used in AI_DETECTION_MODE = 'accurate').
TABLE_SEG_MODEL = config('TABLE_SEG_MODEL', default='yolov8s-seg.pt')

# ─ Inference confidence threshold ────────────────────────────────────────────
# Lower = more recall (more tables detected), higher = fewer false positives.
# 0.08 is optimal for nightclub/dark scenes with the custom model.
# Range: 0.05–0.40. Use 0.05 if you still miss tables, 0.15+ for bright scenes.
TABLE_DETECTION_CONFIDENCE = config('TABLE_DETECTION_CONFIDENCE', default=0.06, cast=float)

# ─ Inference IoU threshold ───────────────────────────────────────────────────
# Controls overlap suppression. Lower = more aggressive NMS.
TABLE_DETECTION_IOU = config('TABLE_DETECTION_IOU', default=0.45, cast=float)

# ─ Class filters ─────────────────────────────────────────────────────────────
# None = all classes (correct for custom best.pt with class 0 = 'Table').
# For COCO pretrained fallback: [60] dining table only.
TABLE_DETECTION_CLASSES = None

# Class IDs treated as chairs (used for seat proximity estimation).
# None for custom single-class model. For COCO: [56, 57]
TABLE_CHAIR_CLASSES = None
TABLE_CHAIR_CONFIDENCE = config('TABLE_CHAIR_CONFIDENCE', default=0.25, cast=float)

# ─ Detection pipeline mode ────────────────────────────────────────────────────
#   'smart'    → YOLO + tiling + dark aug + ROI contour refinement  [DEFAULT]
#   'fast'     → YOLO bounding boxes only (maximum speed, no tiling)
#   'accurate' → smart + FastSAM masks (lazy-loaded, slowest)
AI_DETECTION_MODE = config('AI_DETECTION_MODE', default='smart')

# ─ Image tiling (Phase 4 — far table detection) ──────────────────────────────
# Splits image into overlapping tiles and runs YOLO on each.
# Detects small/far tables that single-pass YOLO misses.
# Adds ~200–600ms for smart mode. Disabled in fast mode automatically.
AI_TILE_DETECTION = config('AI_TILE_DETECTION', default=True, cast=bool)

# ROI thumbnail max width for Stage-2 refinement (pixels).
# Capped at 300px internally per Phase 5 SMART MODE constraint.
ROI_DETECT_WIDTH = config('ROI_DETECT_WIDTH', default=256, cast=int)

# ─ Dark-image augmentation pass ──────────────────────────────────────────────
# When True: dark images get 1–2 extra YOLO passes on brightened variants.
# Unique boxes are merged via NMS. Essential for nightclub/lounge images.
AI_AUGMENTED_PASS = config('AI_AUGMENTED_PASS', default=True, cast=bool)

# ─ Bilateral denoising (dark scenes only) ────────────────────────────────────
# Fast bilateral filter (sigma adaptive to darkness level). ~2ms per image.
AI_DENOISE = config('AI_DENOISE', default=True, cast=bool)

# Single-pass pipeline performance controls.
AI_PIPELINE_MAX_IMAGE_SIDE = config('AI_PIPELINE_MAX_IMAGE_SIDE', default=960, cast=int)
AI_DETECTION_CACHE_PREFIX = config('AI_DETECTION_CACHE_PREFIX', default='ai-detection')
AI_DETECTION_CACHE_TIMEOUT = config('AI_DETECTION_CACHE_TIMEOUT', default=300, cast=int)
AI_RENDER_FLOORPLAN = config('AI_RENDER_FLOORPLAN', default=True, cast=bool)

# ─ Debug artefacts ────────────────────────────────────────────────────────────
# Set True to save raw YOLO boxes + ROI outlines + perspective warp to
# media/debug_ai/ on every detection request. Enable during testing, disable in prod.
DEBUG_AI_DETECTION = config('DEBUG_AI_DETECTION', default=False, cast=bool)

# ─ Authentication ─────────────────────────────────────────────────────────────
LOGIN_URL = 'login'
LOGIN_REDIRECT_URL = 'dashboard'
LOGOUT_REDIRECT_URL = 'login'

# ─ CORS (Cross-Origin Resource Sharing) ────────────────────────────────────────
# Allow Flutter Web and any mobile app to reach our APIs and media files
CORS_ALLOWED_ORIGINS = [
    "http://localhost:7070",
    "http://127.0.0.1:7070",
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://localhost:9090",
    "http://127.0.0.1:9090",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

CORS_ALLOW_ALL_ORIGINS = True

# Allow CORS on API routes AND media files (so Flutter can load room images)
CORS_URLS_REGEX = r'^/(api/public|media)/.*$'
