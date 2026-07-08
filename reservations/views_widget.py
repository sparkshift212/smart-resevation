import json
from django.http import HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST
from django.utils import timezone
from .models import Venue, Layout, Table, Reservation, WebsiteSyncConfig, Pack, Product, PackCategory
from django.core.files.storage import default_storage
from django.views.decorators.csrf import csrf_exempt
from django.db.models import Prefetch

def validate_api_key(request):
    """Validates the API key from the request headers or data."""
    api_key = request.headers.get('X-API-Key') or request.GET.get('api_key') or request.POST.get('api_key')
    if not api_key:
        return None
    
    try:
        # 1. Check if it matches a specific Venue key
        venue = Venue.objects.filter(public_key=api_key).first()
        if venue:
            return venue
            
        # 2. Check if it matches the singleton WebsiteSyncConfig key
        config = WebsiteSyncConfig.objects.filter(public_key=api_key).first()
        if config:
            return Venue.objects.first() # Default to first venue for singleton config
            
        return None
    except Exception:
        return None

@require_GET
def public_layouts(request):
    """Returns a list of public layouts for a venue."""
    venue = validate_api_key(request)
    if not venue:
        return JsonResponse({'error': 'Invalid API Key'}, status=401)
    
    # Return all valid layouts (excluding Vision Drafts) so they appear in the widget automatically.
    # Order so the active one is listed first.
    layouts = Layout.objects.filter(venue=venue).exclude(name__icontains="Vision Draft").order_by('-is_active', '-created_at').only('id', 'name', 'image')
    data = []
    for l in layouts:
        data.append({
            'id': l.id,
            'name': l.name,
            'image': request.build_absolute_uri(l.image.url) if l.image else None
        })
    return JsonResponse(data, safe=False)

@require_GET
def public_layout(request, layout_id=None):
    """Returns details for a specific layout, including tables and their status."""
    venue = validate_api_key(request)
    if not venue:
        return JsonResponse({'error': 'Invalid API Key'}, status=401)
    
    if not layout_id:
        layout = Layout.objects.filter(venue=venue).first()
    else:
        layout = Layout.objects.filter(venue=venue, id=layout_id).first()
        
    if not layout:
        return JsonResponse({'error': 'Layout not found'}, status=404)
        
    today = timezone.now().date()
    tables = Table.objects.filter(layout=layout).prefetch_related(
        Prefetch('reservations', queryset=Reservation.objects.filter(date=today))
    )
    
    table_data = []
    for t in tables:
        status = 'available'
        if t.reservations.exists():
            status = 'reserved'
            
        table_data.append({
            'id': t.id,
            'label': t.label,
            'seats': t.seats,
            'pos_x': t.pos_x,
            'pos_y': t.pos_y,
            'status': status,
            'current_reservation': t.reservations.first().id if status == 'reserved' else None
        })
        
    return JsonResponse({
        'id': layout.id,
        'name': layout.name,
        'image': request.build_absolute_uri(layout.image.url) if layout.image else None,
        'tables': table_data
    })

@require_GET
def public_packs(request):
    """Returns available packs for the venue."""
    venue = validate_api_key(request)
    if not venue:
        return JsonResponse({'error': 'Invalid API Key'}, status=401)
    
    table_id = request.GET.get('table_id')
    packs = Pack.objects.filter(is_active=True).select_related('category').prefetch_related('products')
    if table_id:
        packs = packs.filter(tables__id=table_id)
    data = []
    for p in packs:
        data.append({
            'id': p.id,
            'name': p.name,
            'description': p.description,
            'price': str(p.price),
            'badge': getattr(p, 'badge', ''),
            'image': request.build_absolute_uri(p.image.url) if hasattr(p, 'image') and p.image else None,
            'max_product_selection': p.max_product_selection,
            'products': list(p.products.values('id', 'name'))
        })
    return JsonResponse(data, safe=False)

@require_GET
def public_products(request):
    """Returns available products for the venue."""
    venue = validate_api_key(request)
    if not venue:
        return JsonResponse({'error': 'Invalid API Key'}, status=401)
    
    table_id = request.GET.get('table_id')
    products = Product.objects.filter(is_active=True).select_related('category')
    if table_id:
        products = products.filter(tables__id=table_id).distinct()
        
    data = []
    for p in products:
        data.append({
            'id': p.id,
            'name': p.name,
            'price': str(p.price),
            'image': request.build_absolute_uri(p.image.url) if hasattr(p, 'image') and p.image else None
        })
    return JsonResponse(data, safe=False)

@require_GET
def public_config(request):
    """Returns the widget configuration for the venue."""
    venue = validate_api_key(request)
    if not venue:
        return JsonResponse({'error': 'Invalid API Key'}, status=401)
    
    config = WebsiteSyncConfig.objects.filter(venue=venue).first()
    if not config:
        config = WebsiteSyncConfig.get_singleton()
        
    return JsonResponse({
        'venue_name': config.venue_name or venue.name,
        'accent_color': config.accent_color,
        'background_color': config.background_color,
        'card_color': config.card_color,
        'text_color': config.text_color,
        'font_family': config.font_family,
        'button_radius': config.button_radius,
        'show_packs': getattr(config, 'show_packs', True),
        'show_products': getattr(config, 'show_products', True),
        'brand_logo': request.build_absolute_uri(config.brand_logo.url) if config.brand_logo else None
    })

@require_POST
@csrf_exempt
def public_reserve(request):
    """Handles reservation submission from the widget."""
    venue = validate_api_key(request)
    if not venue:
        return JsonResponse({'error': 'Invalid API Key'}, status=401)
    
    try:
        data = json.loads(request.body)
        from .models import Client
        phone = data.get('phone')
        name = data.get('name', 'Guest')
        
        # Try to find client by phone, update name if it was just a generic "Guest" before
        client, created = Client.objects.get_or_create(
            phone=phone,
            defaults={
                'first_name': name,
                'last_name': '',
                'email': f"{phone}@smart-reserve.com" # Placeholder email since it's unique/mandatory
            }
        )
        if not created and name != 'Guest':
            client.first_name = name
            client.save(update_fields=['first_name'])
        
        table = Table.objects.get(id=data.get('table_id'))
        
        res = Reservation.objects.create(
            client=client,
            table=table,
            date=data.get('date'),
            start_time=data.get('time'),
            party_size=data.get('guests', 2),
            total_price=data.get('total_price', 0.00),
            status='pending',
            source='web'
        )
        
        # Add packs and products
        if data.get('pack_ids'):
            res.pack = Pack.objects.filter(id__in=data.get('pack_ids')).first()
            res.save()
            
        if data.get('product_ids'):
            res.products.add(*Product.objects.filter(id__in=data.get('product_ids')))
            
        return JsonResponse({'status': 'ok', 'success': True, 'reservation_id': res.id})
    except Exception as e:
        return JsonResponse({'status': 'error', 'error': str(e)}, status=400)


@require_POST
@csrf_exempt
def mobile_reserve(request):
    """
    Handles reservation submission from the Mobile App.
    Automatically assigns the first available table that fits the party size.
    No table selection needed from the client.
    """
    venue = validate_api_key(request)
    if not venue:
        return JsonResponse({'error': 'Invalid API Key'}, status=401)

    try:
        data = json.loads(request.body)
        from .models import Client
        from django.db.models import Q

        name = data.get('name', 'Guest')
        phone = data.get('phone', '0000000000')
        reservation_date = data.get('date')
        reservation_time = data.get('time')
        party_size = int(data.get('party_size', data.get('guests', 2)))
        special_requests = data.get('special_requests', '')

        # ── 1. Find or create client ──────────────────────────────────────────
        client, created = Client.objects.get_or_create(
            phone=phone,
            defaults={
                'first_name': name,
                'last_name': '',
                'email': f"{phone}@smart-reserve.com",
            }
        )
        if not created and name != 'Guest':
            client.first_name = name
            client.save(update_fields=['first_name'])

        # ── 2. Auto-assign first available table that fits party_size ─────────
        # Get IDs of tables already reserved on this date
        reserved_table_ids = Reservation.objects.filter(
            date=reservation_date,
            status__in=['pending', 'confirmed', 'seated']
        ).values_list('table_id', flat=True)

        table = Table.objects.filter(
            seats__gte=party_size,
            status__in=['available', 'reserved'],
            layout__is_active=True,
        ).exclude(id__in=reserved_table_ids).order_by('seats').first()

        if not table:
            return JsonResponse({
                'status': 'error',
                'error': f'No available table for {party_size} guests on {reservation_date}. Please try another date or time.'
            }, status=400)

        # ── 3. Create reservation ─────────────────────────────────────────────
        res = Reservation.objects.create(
            client=client,
            table=table,
            date=reservation_date,
            start_time=reservation_time,
            party_size=party_size,
            total_price=0.00,
            status='pending',
            source='api',
            special_requests=special_requests,
        )

        return JsonResponse({
            'status': 'ok',
            'success': True,
            'reservation_id': res.id,
            'table_assigned': table.label,
            'message': f'Table {table.label} has been reserved for you.'
        })

    except Exception as e:
        return JsonResponse({'status': 'error', 'error': str(e)}, status=400)

@require_GET
def booking_widget(request):
    """
    Serves the premium luxury booking widget JavaScript (Black & Gold).
    """
    base_url = f"{request.scheme}://{request.get_host()}/"
    api_key = request.GET.get('api_key', '')
    config = WebsiteSyncConfig.get_singleton()
    
    js_content = """
(function() {
    const apiKey = "__API_KEY__" || document.currentScript.dataset.apiKey;
    const API_BASE = "__BASE_URL__";
    
    const TOKENS = {
        primary: '__PRIMARY__',
        background: '__BACKGROUND__',
        card: '__CARD__',
        text: '__TEXT__',
        font: '__FONT__',
        radius: '__RADIUS__',
        border: 'rgba(255, 255, 255, 0.1)',
        textSec: 'rgba(255, 255, 255, 0.6)'
    };

    const style = document.createElement('style');
    style.innerHTML = `
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700;800&family=Montserrat:wght@400;500;600;700;800&family=Playfair+Display:wght@700&family=Poppins:wght@400;500;600;700;800&family=Roboto:wght@400;500;700&display=swap');

        .sr-widget-root {
            --sr-primary: ${TOKENS.primary};
            --sr-background: ${TOKENS.background};
            --sr-card: ${TOKENS.card};
            --sr-text: ${TOKENS.text};
            --sr-font: ${TOKENS.font};
            --sr-radius: ${TOKENS.radius};
            --sr-border: ${TOKENS.border};
            --sr-text-sec: ${TOKENS.textSec};

            font-family: var(--sr-font), sans-serif;
            color: var(--sr-text);
            background: var(--sr-background);
            min-height: 100vh;
            padding-bottom: 50px;
            position: relative;
            overflow-x: hidden;
        }

        .sr-container {
            max-width: 900px;
            margin: 0 auto;
            padding: 20px;
            position: relative;
            z-index: 2;
        }

        .sr-header {
            text-align: center;
            padding: 80px 20px;
            background: linear-gradient(to bottom, rgba(0,0,0,0.9), var(--sr-background)), url('https://images.unsplash.com/photo-1514362545857-3bc16c4c7d1b?auto=format&fit=crop&q=80&w=2000');
            background-size: cover;
            background-position: center;
            border-bottom: 1px solid var(--sr-border);
        }

        .sr-title {
            font-family: 'Playfair Display', serif;
            font-size: 48px;
            text-transform: uppercase;
            letter-spacing: 6px;
            margin: 0;
            line-height: 1.2;
        }

        .sr-title span { color: var(--sr-primary); }

        .sr-subtitle {
            color: var(--sr-text-sec);
            font-size: 14px;
            margin-top: 15px;
            letter-spacing: 2px;
            font-weight: 500;
        }

        /* ── Form Section ── */
        .sr-form-card {
            background: var(--sr-card);
            backdrop-filter: blur(20px);
            border: 1px solid var(--sr-border);
            border-radius: var(--sr-radius);
            padding: 40px;
            margin-top: -60px;
            box-shadow: 0 40px 100px rgba(0,0,0,0.6);
        }

        .sr-input-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 24px;
            margin-bottom: 30px;
        }

        @media (max-width: 600px) {
            .sr-input-grid { grid-template-columns: 1fr; }
        }

        .sr-input-group {
            position: relative;
        }

        .sr-label {
            display: block;
            font-size: 10px;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 2px;
            color: var(--sr-text-sec);
            margin-bottom: 10px;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .sr-label i { font-size: 16px; color: var(--sr-primary); }

        .sr-input {
            width: 100%;
            background: rgba(255,255,255,0.03);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 16px;
            padding: 16px 20px;
            color: #fff;
            font-size: 15px;
            font-weight: 500;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            box-sizing: border-box;
            color-scheme: dark;
        }

        .sr-input::-webkit-calendar-picker-indicator {
            cursor: pointer;
            opacity: 0.5;
            transition: opacity 0.3s ease;
        }

        .sr-input::-webkit-calendar-picker-indicator:hover {
            opacity: 1;
        }

        .sr-input:focus {
            outline: none;
            border-color: var(--sr-primary);
            background: rgba(255, 255, 255, 0.05);
            box-shadow: 0 0 0 4px var(--sr-primary)33;
        }

        .sr-input option {
            background: #111;
            color: #fff;
        }

        .sr-btn {
            background: var(--sr-primary);
            color: #fff;
            border: none;
            border-radius: var(--sr-radius);
            padding: 20px 40px;
            font-weight: 800;
            font-size: 15px;
            text-transform: uppercase;
            letter-spacing: 3px;
            cursor: pointer;
            transition: all 0.4s;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 12px;
            width: 100%;
            box-shadow: 0 10px 30px var(--sr-primary)33;
        }

        .sr-btn:hover:not(:disabled) {
            transform: translateY(-4px);
            box-shadow: 0 20px 40px var(--sr-primary)66;
            filter: brightness(1.1);
        }

        .sr-btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
            filter: grayscale(1);
        }

        /* ── Table Selection ── */
        .sr-divider {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 24px;
            margin: 80px 0 50px;
        }

        .sr-divider-line {
            height: 1px;
            flex: 1;
            background: linear-gradient(to right, transparent, var(--sr-primary), transparent);
            opacity: 0.3;
        }

        .sr-divider-text {
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 4px;
            font-size: 13px;
            color: var(--sr-primary);
            display: flex;
            align-items: center;
            gap: 12px;
        }

        .sr-floor-container {
            position: relative;
            background: var(--sr-background);
            border: 1px solid var(--sr-border);
            border-radius: var(--sr-radius);
            overflow: hidden;
            box-shadow: 0 30px 60px rgba(0,0,0,0.5);
        }

        .sr-floor-img {
            width: 100%;
            display: block;
            opacity: 0.7;
            transition: transform 0.5s;
        }

        .sr-table-marker {
            position: absolute;
            width: 42px;
            height: 42px;
            border-radius: 50% 50% 50% 4px;
            background: var(--sr-background);
            border: 2px solid var(--sr-primary);
            color: var(--sr-primary);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 13px;
            font-weight: 900;
            cursor: pointer;
            transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
            transform: translate(-50%, -100%) rotate(-45deg);
            z-index: 10;
            box-shadow: 0 5px 15px rgba(0,0,0,0.5);
            margin-top: -2px;
        }

        .sr-table-marker span {
            transform: rotate(45deg);
            display: block;
        }

        .sr-table-marker.selected {
            background: var(--sr-primary);
            color: #fff;
            box-shadow: 0 0 30px var(--sr-primary), 0 0 10px var(--sr-primary)80;
            transform: translate(-50%, -110%) rotate(-45deg) scale(1.15);
            border-color: #fff;
        }

        .sr-table-marker.selected::before {
            content: '';
            position: absolute;
            width: 60px;
            height: 60px;
            border: 2px solid var(--sr-primary);
            border-radius: 12px;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%) rotate(45deg);
            pointer-events: none;
            opacity: 0.3;
            animation: sr-pulse 2s infinite;
        }

        @keyframes sr-pulse {
            0% { transform: translate(-50%, -50%) rotate(45deg) scale(0.8); opacity: 0.5; }
            100% { transform: translate(-50%, -50%) rotate(45deg) scale(1.2); opacity: 0; }
        }

        .sr-table-marker.reserved {
            opacity: 0.2;
            cursor: not-allowed;
            border-color: #555;
            color: #555;
        }

        .sr-selection-pill {
            display: inline-flex;
            align-items: center;
            gap: 10px;
            background: var(--sr-primary)26;
            border: 1px solid var(--sr-primary);
            color: var(--sr-primary);
            padding: 12px 24px;
            border-radius: 20px;
            font-size: 13px;
            font-weight: 800;
            margin-top: 30px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        /* ── Item Selection ── */
        .sr-items-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
        }
        @media (max-width: 768px) {
            .sr-items-grid { grid-template-columns: 1fr; }
        }

        .sr-luxury-card {
            background: var(--sr-card);
            border: 1px solid var(--sr-border);
            border-radius: var(--sr-radius);
            padding: 20px;
            display: flex;
            align-items: center;
            gap: 20px;
            cursor: pointer;
            transition: all 0.3s;
        }

        .sr-luxury-card:hover {
            background: rgba(255,255,255,0.05);
            border-color: var(--sr-primary)66;
        }

        .sr-luxury-card.selected {
            border-color: var(--sr-primary);
            background: var(--sr-primary)1a;
            box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        }

        .sr-card-img {
            width: 80px;
            height: 80px;
            border-radius: var(--sr-radius);
            object-fit: cover;
            background: #151515;
            border: 1px solid rgba(255,255,255,0.05);
        }

        .sr-card-info { flex: 1; }
        .sr-card-title { font-weight: 700; font-size: 15px; text-transform: uppercase; letter-spacing: 1px; }
        .sr-card-price { font-size: 18px; font-weight: 800; color: var(--sr-primary); margin-top: 6px; }

        .sr-check {
            width: 28px;
            height: 28px;
            border-radius: 50%;
            border: 2px solid rgba(255,255,255,0.1);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 16px;
            transition: all 0.3s;
        }
        .sr-luxury-card.selected .sr-check {
            background: var(--sr-primary);
            color: #fff;
            border-color: var(--sr-primary);
            transform: scale(1.1);
        }

        /* ── Summary & Total ── */
        .sr-summary-box {
            background: var(--sr-card);
            border: 1px solid var(--sr-border);
            border-radius: var(--sr-radius);
            padding: 30px;
            margin-top: 40px;
        }

        .sr-summary-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
            gap: 24px;
            border-bottom: 1px solid rgba(255,255,255,0.05);
            padding-bottom: 30px;
            margin-bottom: 30px;
        }

        .sr-summary-item {
            display: flex;
            align-items: center;
            gap: 16px;
        }
        .sr-summary-item i { font-size: 24px; color: var(--sr-primary); opacity: 0.9; }
        .sr-summary-label { font-size: 10px; text-transform: uppercase; color: var(--sr-text-sec); font-weight: 700; letter-spacing: 1px; }
        .sr-summary-val { font-size: 14px; font-weight: 700; margin-top: 4px; color: #fff; }

        .sr-footer-flex {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 40px;
        }
        @media (max-width: 600px) {
            .sr-footer-flex { flex-direction: column; text-align: center; gap: 20px; }
        }

        .sr-total-display {
            background: rgba(0,0,0,0.4);
            border: 1px solid var(--sr-border);
            border-radius: 20px;
            padding: 16px 32px;
            display: flex;
            align-items: center;
            gap: 20px;
        }

        .sr-thank-you {
            font-family: 'Playfair Display', serif;
            font-style: italic;
            font-size: 36px;
            color: var(--sr-primary);
            line-height: 1;
            text-align: right;
        }
        @media (max-width: 600px) { .sr-thank-you { text-align: center; } }

        .sr-thank-you span {
            display: block;
            font-family: var(--sr-font), sans-serif;
            font-style: normal;
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 2px;
            opacity: 0.5;
            margin-top: 8px;
            color: #fff;
        }

        .spin { animation: sr-spin 1s linear infinite; display: inline-block; }
        @keyframes sr-spin { to { transform: rotate(360deg); } }
    `;
    document.head.appendChild(style);
    
    // Material Symbols
    const icons = document.createElement('link');
    icons.rel = 'stylesheet';
    icons.href = 'https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@24,400,0,0';
    document.head.appendChild(icons);

    let state = {
        step: 1,
        name: '',
        phone: '',
        date: new Date().toISOString().split('T')[0],
        time: '20:00',
        guests: 2,
        area: 'VIP Lounge',
        selectedTable: null,
        selectedTableLabel: '',
        selectedTableSeats: 0,
        selectedLayoutData: null,
        packs: [],
        products: [],
        selectedPacks: [],
        selectedProducts: [],
        selectedPackProducts: [],
        config: {},
        countryCode: '+212',
        countryFlag: 'ma',
        layouts: [],
        selectedLayoutId: null,
        assignedPack: null,
        assignedTotalPrice: 0
    };

    const countries = [
        { name: 'Morocco', code: '+212', flag: 'ma' },
        { name: 'France', code: '+33', flag: 'fr' },
        { name: 'Spain', code: '+34', flag: 'es' },
        { name: 'UAE', code: '+971', flag: 'ae' },
        { name: 'USA', code: '+1', flag: 'us' },
        { name: 'UK', code: '+44', flag: 'gb' }
    ];

    const container = document.querySelector(document.currentScript.dataset.container || '#smart-reserve-widget');

    async function fetchData(endpoint) {
        const sep = endpoint.includes('?') ? '&' : '?';
        const url = `${API_BASE}${endpoint}${sep}api_key=${apiKey}&_t=${new Date().getTime()}`;
        const res = await fetch(url);
        return await res.json();
    }

    async function init() {
        try {
            state.config = await fetchData('api/public/config/');
            state.layouts = await fetchData('api/public/layouts/');
            if (state.layouts.length > 0) {
                state.selectedLayoutId = state.layouts[0].id;
                state.area = state.layouts[0].name;
            }
            render();
        } catch (e) {
            console.error('SR Widget Init Error:', e);
            container.innerHTML = '<div style="color:white;text-align:center;padding:20px;">Unable to load booking engine. Check API key and connection.</div>';
        }
    }

    function render() {
        if (!container) return;
        
        let content = '';

        if (state.step === 1) {
            content = `
                <div class="sr-header">
                    <h1 class="sr-title">BOOK YOUR <span>TABLE</span></h1>
                    <p class="sr-subtitle">Reserve your table and enjoy an unforgettable experience</p>
                </div>
                <div class="sr-container">
                    <div class="sr-form-card">
                        <div class="sr-input-grid">
                            <div class="sr-input-group">
                                <label class="sr-label"><i class="material-symbols-outlined">person</i> Full Name</label>
                                <input type="text" class="sr-input" placeholder="EX: JOHN DOE" value="${state.name}" oninput="SR_updateState('name', this.value)">
                            </div>
                            <div class="sr-input-group">
                                <label class="sr-label"><i class="material-symbols-outlined">call</i> Phone Number</label>
                                <div style="display:flex; gap:10px;">
                                    <div style="position:relative; cursor:pointer;" onclick="document.getElementById('sr-country-list').style.display='block'">
                                        <div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.08); border-radius:12px; padding:0 12px; height:100%; display:flex; align-items:center; gap:8px;">
                                            <img src="https://flagcdn.com/w20/${state.countryFlag}.png" width="20">
                                            <span style="font-size:12px; opacity:0.7;">${state.countryCode}</span>
                                        </div>
                                        <div id="sr-country-list" style="display:none; position:absolute; top:100%; left:0; width:180px; background:#111; border:1px solid ${TOKENS.border}; border-radius:12px; z-index:100; margin-top:8px; box-shadow:0 10px 30px rgba(0,0,0,0.5); max-height:200px; overflow-y:auto;">
                                            ${countries.map(c => `
                                                <div style="padding:10px 15px; display:flex; align-items:center; gap:10px; border-bottom:1px solid rgba(255,255,255,0.05);" onclick="event.stopPropagation(); SR_updateCountry('${c.code}', '${c.flag}'); document.getElementById('sr-country-list').style.display='none'">
                                                    <img src="https://flagcdn.com/w20/${c.flag}.png" width="20">
                                                    <span style="font-size:13px;">${c.name} (${c.code})</span>
                                                </div>
                                            `).join('')}
                                        </div>
                                    </div>
                                    <input type="text" class="sr-input" placeholder="600000000" maxlength="10" value="${state.phone}" oninput="this.value = this.value.replace(/[^0-9]/g, ''); SR_updateState('phone', this.value)">
                                </div>
                            </div>
                            <div class="sr-input-group">
                                <label class="sr-label"><i class="material-symbols-outlined">calendar_today</i> Date</label>
                                <input type="date" class="sr-input" value="${state.date}" onchange="SR_updateState('date', this.value)">
                            </div>
                            <div class="sr-input-group">
                                <label class="sr-label"><i class="material-symbols-outlined">schedule</i> Time</label>
                                <input type="time" class="sr-input" value="${state.time}" onchange="SR_updateState('time', this.value)">
                            </div>
                            <div class="sr-input-group">
                                <label class="sr-label"><i class="material-symbols-outlined">group</i> Guests</label>
                                <input type="number" class="sr-input" value="${state.guests}" oninput="SR_updateState('guests', this.value)">
                            </div>
                            <div class="sr-input-group">
                                <label class="sr-label"><i class="material-symbols-outlined">chair_alt</i> Room / Area</label>
                                <select class="sr-input" onchange="SR_updateLayout(this.value)">
                                    ${state.layouts.map(l => `
                                        <option value="${l.id}" ${state.selectedLayoutId == l.id ? 'selected' : ''}>${l.name}</option>
                                    `).join('')}
                                </select>
                            </div>
                        </div>
                        <button class="sr-btn" onclick="SR_nextStep()">
                            <i class="material-symbols-outlined">calendar_add_on</i> Find Table
                        </button>
                    </div>
                </div>
            `;
        } else if (state.step === 2) {
            content = `
                <div class="sr-container">
                    <div class="sr-divider">
                        <div class="sr-divider-line"></div>
                        <div class="sr-divider-text">
                            <i class="material-symbols-outlined">crown</i> CHOOSE YOUR TABLE
                        </div>
                        <div class="sr-divider-line"></div>
                    </div>
                    
                    <div class="sr-floor-container">
                        ${state.selectedLayoutData?.image ? `<img src="${state.selectedLayoutData.image}" class="sr-floor-img">` : '<div style="height:400px; display:flex; align-items:center; justify-content:center; color:#555;">Loading floor plan...</div>'}
                        ${(state.selectedLayoutData?.tables || []).map(t => `
                            <div class="sr-table-marker ${t.status} ${state.selectedTable === t.id ? 'selected' : ''}" 
                                 style="left: ${t.pos_x}%; top: ${t.pos_y}%;"
                                 onclick="${t.status === 'available' ? `SR_selectTable(${t.id}, '${t.label}', ${t.seats})` : ''}">
                                 <span>${t.label}</span>
                            </div>
                        `).join('')}
                    </div>

                    ${state.selectedTable ? `
                        <div class="sr-selection-pill">
                            <i class="material-symbols-outlined" style="font-size:18px">table_restaurant</i>
                            Table ${state.selectedTableLabel} • ${state.selectedTableSeats} seats
                        </div>
                    ` : ''}

                    <div style="display: grid; grid-template-columns: 1fr 2fr; gap: 20px; margin-top: 40px;">
                        <button class="sr-btn" style="background: transparent; color: ${TOKENS.primary}; border: 1px solid ${TOKENS.primary};" onclick="SR_prevStep()">Back</button>
                        <button class="sr-btn" ${!state.selectedTable ? 'disabled' : ''} onclick="SR_nextStep()">Continue to Items</button>
                    </div>
                </div>
            `;
        } else if (state.step === 3) {
            content = `
                <div class="sr-container">
                    <div class="sr-items-grid">
                        ${state.packs.length > 0 ? `
                        <div>
                            <div class="sr-divider" style="margin: 0 0 30px 0;">
                                <div class="sr-divider-text"><i class="material-symbols-outlined">star</i> YOUR PACKAGE</div>
                            </div>
                            <div style="display: flex; flex-direction: column; gap: 16px;">
                                ${state.packs.map(p => `
                                    <div class="sr-luxury-card ${state.selectedPacks.includes(p.id) ? 'selected' : ''}" onclick="SR_togglePack(${p.id})" style="margin-bottom: 8px;">
                                        <img src="${p.image || 'https://images.unsplash.com/photo-1549465220-1d8c9d9c674a?w=200'}" class="sr-card-img">
                                        <div class="sr-card-info">
                                            <div class="sr-card-title">${p.name} ${p.badge ? `<span style="font-size:8px; background:${TOKENS.primary}; color:#000; padding:2px 6px; border-radius:4px; margin-left:6px; font-weight:800;">${p.badge}</span>` : ''}</div>
                                            <div class="sr-card-price">${p.price} DH</div>
                                        </div>
                                        <div class="sr-check"><i class="material-symbols-outlined">check</i></div>
                                    </div>
                                    ${p.products && p.products.length > 0 ? (
                                        (state.selectedPacks.includes(p.id) && p.max_product_selection) ? `
                                            <div style="margin: -5px 0 20px 15px; padding: 15px; background: rgba(0,0,0,0.2); border-left: 2px solid ${TOKENS.primary}; border-radius: 0 12px 12px 0;">
                                                <div style="font-size: 11px; font-weight: 800; color: ${TOKENS.primary}; text-transform: uppercase; margin-bottom: 10px;">Choose up to ${p.max_product_selection} products from this pack</div>
                                                <div style="display: grid; grid-template-columns: 1fr; gap: 8px;">
                                                    ${p.products.map(pr => `
                                                        <div class="sr-luxury-card ${(state.packSelections && state.packSelections[p.id] && state.packSelections[p.id].includes(pr.id)) ? 'selected' : ''}" 
                                                             onclick="SR_togglePackSelection(${p.id}, ${pr.id}, ${p.max_product_selection})"
                                                             style="padding: 8px 12px; border-radius: 8px; height: auto; gap: 12px;">
                                                            <div style="flex: 1; font-size: 11px; font-weight: 700;">${pr.name}</div>
                                                            <div class="sr-check" style="width: 18px; height: 18px; font-size: 10px;">
                                                                <i class="material-symbols-outlined" style="font-size: 12px;">check</i>
                                                            </div>
                                                        </div>
                                                    `).join('')}
                                                </div>
                                            </div>
                                        ` : `
                                            <div style="margin: -5px 0 20px 15px; padding: 5px 12px; border-left: 2px solid ${TOKENS.primary}; font-size: 10px; color: ${TOKENS.textSec};">
                                                <strong style="color:${TOKENS.primary}; text-transform:uppercase; letter-spacing:1px; margin-right:5px;">Included:</strong> 
                                                ${p.products.map(pr => pr.name).join(' • ')}
                                            </div>
                                        `
                                    ) : ''}
                                `).join('')}
                            </div>
                        </div>
                        ` : ''}

                        ${state.products.length > 0 ? `
                        <div>
                            <div class="sr-divider" style="margin: 0 0 30px 0;">
                                <div class="sr-divider-text"><i class="material-symbols-outlined">restaurant_menu</i> CHOOSE YOUR ITEMS</div>
                            </div>
                            <div style="display: flex; flex-direction: column; gap: 16px;">
                                ${state.products.map(p => `
                                    <div class="sr-luxury-card ${state.selectedProducts.includes(p.id) ? 'selected' : ''}" onclick="SR_toggleProduct(${p.id})">
                                        <img src="${p.image || 'https://images.unsplash.com/photo-1546069901-ba9599a7e63c?w=200'}" class="sr-card-img">
                                        <div class="sr-card-info">
                                            <div class="sr-card-title">${p.name}</div>
                                            <div class="sr-card-price" style="font-size:14px; opacity:0.8;">${p.price} DH</div>
                                        </div>
                                        <div class="sr-check"><i class="material-symbols-outlined">check</i></div>
                                    </div>
                                `).join('')}
                            </div>
                        </div>
                        ` : ''}
                    </div>

                    <div class="sr-summary-box">
                        <div class="sr-divider" style="margin: 0 0 30px 0; justify-content: flex-start;">
                            <div class="sr-divider-text"><i class="material-symbols-outlined">receipt_long</i> RESERVATION SUMMARY</div>
                        </div>
                        <div class="sr-summary-grid">
                            <div class="sr-summary-item">
                                <i class="material-symbols-outlined">calendar_today</i>
                                <div><div class="sr-summary-label">Date</div><div class="sr-summary-val">${state.date}</div></div>
                            </div>
                            <div class="sr-summary-item">
                                <i class="material-symbols-outlined">schedule</i>
                                <div><div class="sr-summary-label">Time</div><div class="sr-summary-val">${state.time}</div></div>
                            </div>
                            <div class="sr-summary-item">
                                <i class="material-symbols-outlined">group</i>
                                <div><div class="sr-summary-label">Guests</div><div class="sr-summary-val">${state.guests} People</div></div>
                            </div>
                            <div class="sr-summary-item">
                                <i class="material-symbols-outlined">chair_alt</i>
                                <div><div class="sr-summary-label">Area</div><div class="sr-summary-val">${state.area}</div></div>
                            </div>
                            <div class="sr-summary-item">
                                <i class="material-symbols-outlined">table_restaurant</i>
                                <div><div class="sr-summary-label">Table</div><div class="sr-summary-val">Table ${state.selectedTableLabel}</div></div>
                            </div>
                        </div>

                        ${state.assignedPack ? `
                        <div style="margin-top: 20px; padding: 25px; background: rgba(197, 160, 89, 0.05); border: 1px dashed ${TOKENS.border}; border-radius: 20px;">
                            <div class="sr-summary-label" style="margin-bottom:15px; display:flex; align-items:center; gap:8px;">
                                <i class="material-symbols-outlined" style="font-size:18px; color:${TOKENS.primary};">auto_awesome</i>
                                INCLUDED WITH TABLE: <span style="color:${TOKENS.primary}; font-weight:800;">${state.assignedPack.name}</span>
                            </div>
                            
                            <div style="margin-top: 20px;">
                                <div class="sr-summary-label" style="font-size:9px; margin-bottom:12px; color:${TOKENS.primary}">
                                    ${state.assignedPack.max_product_selection ? `Choose up to ${state.assignedPack.max_product_selection} products` : 'Optional Products'}
                                </div>
                                <div style="display: grid; grid-template-columns: 1fr; gap: 10px;">
                                    ${state.assignedPack.products.map(p => `
                                        <div class="sr-luxury-card ${state.selectedPackProducts.includes(p.id) ? 'selected' : ''}" 
                                             onclick="${state.assignedPack.max_product_selection ? `SR_toggleAssignedPackSelection(${p.id}, ${state.assignedPack.max_product_selection})` : `SR_togglePackProduct(${p.id})`}"
                                             style="padding: 10px 15px; border-radius: 12px; height: auto; gap: 15px;">
                                            <img src="${p.image || 'https://images.unsplash.com/photo-1546069901-ba9599a7e63c?w=100'}" 
                                                 style="width: 40px; height: 40px; border-radius: 8px; object-fit: cover;">
                                            <div style="flex: 1;">
                                                <div style="font-size: 11px; font-weight: 700; text-transform: uppercase;">${p.name}</div>
                                                ${!state.assignedPack.max_product_selection ? `<div style="font-size: 10px; color: ${TOKENS.primary}; opacity: 0.8;">+ ${p.price} DH</div>` : ''}
                                            </div>
                                            <div class="sr-check" style="width: 22px; height: 22px; font-size: 12px;">
                                                <i class="material-symbols-outlined" style="font-size: 14px;">check</i>
                                            </div>
                                        </div>
                                    `).join('')}
                                </div>
                            </div>

                            <div style="display: flex; justify-content: space-between; font-size: 11px; font-weight: 800; border-top: 1px solid rgba(255,255,255,0.05); padding-top: 15px; margin-top: 20px;">
                                <span>BASE PACK PRICE</span>
                                <span style="color:${TOKENS.primary}">${state.assignedPack.price} DH</span>
                            </div>
                        </div>
                        ` : ''}

                        ${state.selectedPacks.length > 0 || state.selectedProducts.length > 0 ? `
                        <div style="margin-top: 24px; padding-top: 20px; border-top: 1px solid rgba(255,255,255,0.05);">
                            <div class="sr-summary-label" style="margin-bottom:12px; display:flex; align-items:center; gap:8px;">
                                <i class="material-symbols-outlined" style="font-size:16px; color:${TOKENS.primary};">shopping_bag</i>
                                YOUR SELECTION
                            </div>
                            <div style="display: flex; flex-wrap: wrap; gap: 8px;">
                                ${state.selectedPacks.map(id => {
                                    const p = state.packs.find(x => x.id === id);
                                    return p ? `<span style="background:${TOKENS.primary}; color:#000; padding:6px 12px; border-radius:6px; font-size:11px; font-weight:800; text-transform:uppercase; letter-spacing:0.5px;">${p.name}</span>` : '';
                                }).join('')}
                                ${state.selectedProducts.map(id => {
                                    const p = state.products.find(x => x.id === id);
                                    return p ? `<span style="background:rgba(255,255,255,0.05); border:1px solid rgba(255,255,255,0.1); color:${TOKENS.textPri}; padding:6px 12px; border-radius:6px; font-size:11px; font-weight:600;">${p.name}</span>` : '';
                                }).join('')}
                            </div>
                        </div>
                        ` : ''}
                        
                        <div class="sr-footer-flex">
                            <div class="sr-total-display">
                                <i class="material-symbols-outlined" style="font-size:32px; color:${TOKENS.primary};">account_balance_wallet</i>
                                <div>
                                    <div class="sr-summary-label">Total Price</div>
                                    <div style="font-size:28px; font-weight:900; color:${TOKENS.primary};" id="sr-total-price">
                                        ${(state.assignedTotalPrice || 0)} DH
                                    </div>
                                </div>
                            </div>
                            <div class="sr-thank-you">
                                Thank You!
                                <span>We look forward to serving you.</span>
                            </div>
                        </div>

                        <div style="display: grid; grid-template-columns: 1fr 2fr; gap: 20px; margin-top: 40px;">
                            <button class="sr-btn" style="background: transparent; color: ${TOKENS.primary}; border: 1px solid ${TOKENS.primary};" onclick="SR_prevStep()">Back</button>
                            <button class="sr-btn" onclick="SR_submit()">
                                <i class="material-symbols-outlined">verified</i> Confirm Reservation
                            </button>
                        </div>
                    </div>
                </div>
            `;
        } else if (state.step === 4) {
            content = `
                <div class="sr-container" style="text-align:center; padding: 120px 20px;">
                    <div style="color: ${TOKENS.primary}; margin-bottom: 40px;">
                        <i class="material-symbols-outlined" style="font-size:120px;">check_circle</i>
                    </div>
                    <h1 class="sr-title" style="font-size:54px;">BOOKING <span>CONFIRMED</span></h1>
                    <p class="sr-subtitle" style="font-size:20px; color:#fff; margin-top: 20px;">Exceptional choice, ${state.name}.</p>
                    <p class="sr-subtitle">A confirmation has been sent to your device.</p>
                    <button class="sr-btn" style="max-width:320px; margin: 60px auto 0;" onclick="SR_reset()">New Reservation</button>
                </div>
            `;
        }

        container.innerHTML = `<div class="sr-widget-root">${content}</div>`;
        
        if (state.step === 3) {
            let total = parseFloat(state.assignedTotalPrice || 0);
            const assignedId = state.assignedPack ? state.assignedPack.id : null;

            // Add selected extra products from the assigned pack
            if (state.assignedPack && state.assignedPack.products && !state.assignedPack.max_product_selection) {
                state.selectedPackProducts.forEach(id => {
                    const p = state.assignedPack.products.find(x => x.id === id);
                    if (p) total += parseFloat(p.price);
                });
            }

            state.selectedPacks.forEach(id => {
                if (id === assignedId) return; 
                const p = state.packs.find(x => x.id === id);
                if (p) total += parseFloat(p.price);
            });
            state.selectedProducts.forEach(id => {
                const p = state.products.find(x => x.id === id);
                if (p) total += parseFloat(p.price);
            });
            const totalEl = document.getElementById('sr-total-price');
            if (totalEl) totalEl.innerText = total.toFixed(2) + ' DH';
            state.lastCalculatedTotal = total; // Store for submission
        }
    }

    window.SR_updateState = (key, val) => {
        state[key] = val;
    };

    window.SR_updateLayout = (id) => {
        state.selectedLayoutId = id;
        const layout = state.layouts.find(l => l.id == id);
        if (layout) state.area = layout.name;
    };

    window.SR_updateCountry = (code, flag) => {
        state.countryCode = code;
        state.countryFlag = flag;
        render();
    };

    // Close country list on outside click
    window.onclick = (e) => {
        const list = document.getElementById('sr-country-list');
        if (list && !e.target.closest('#sr-country-list') && !e.target.closest('[onclick*="sr-country-list"]')) {
            list.style.display = 'none';
        }
    };

    window.SR_nextStep = async () => {
        const btn = document.querySelector('.sr-btn');
        if (btn) btn.innerHTML = '<i class="material-symbols-outlined spin">refresh</i>';
        
        try {
            if (state.step === 1) {
                if (!state.name || state.name.trim().length < 3) {
                    alert('Please enter your full name.');
                    if (btn) btn.innerHTML = '<i class="material-symbols-outlined">calendar_add_on</i> Find Table';
                    return;
                }
                if (!state.phone || state.phone.length < 9 || state.phone.length > 10) {
                    alert('Please enter a valid phone number (9 to 10 digits).');
                    if (btn) btn.innerHTML = '<i class="material-symbols-outlined">calendar_add_on</i> Find Table';
                    return;
                }
                state.selectedLayoutData = await fetchData(`api/public/layout/${state.selectedLayoutId}/`);
            } else if (state.step === 2) {
                state.packs = await fetchData(`api/public/packs/?table_id=${state.selectedTable}`);
                state.products = await fetchData(`api/public/products/?table_id=${state.selectedTable}`);
            }
            state.step++;
        } catch (e) {
            alert('Error loading data. Please try again.');
        } finally {
            render();
            window.scrollTo({ top: 0, behavior: 'smooth' });
        }
    };

    window.SR_prevStep = () => {
        state.step--;
        render();
        window.scrollTo({ top: 0, behavior: 'smooth' });
    };

    window.SR_selectTable = async (id, label, seats) => {
        state.selectedTable = id;
        state.selectedTableLabel = label;
        state.selectedTableSeats = seats;
        
        try {
            const data = await fetchData(`api/table/${id}/details/`);
            state.assignedPack = data.pack;
            state.assignedTotalPrice = data.total_price;
            state.selectedPackProducts = []; // Not selected by default anymore
        } catch (e) {
            state.assignedPack = null;
            state.assignedTotalPrice = 0;
            state.selectedPackProducts = [];
        }
        
        // Reset selections
        state.selectedPacks = [];
        state.packSelections = {};
        
        render();
    };

    window.SR_togglePack = (id) => {
        const idx = state.selectedPacks.indexOf(id);
        if (idx > -1) state.selectedPacks.splice(idx, 1);
        else state.selectedPacks.push(id);
        render();
    };

    window.SR_toggleProduct = (id) => {
        const idx = state.selectedProducts.indexOf(id);
        if (idx > -1) state.selectedProducts.splice(idx, 1);
        else state.selectedProducts.push(id);
        render();
    };

    window.SR_togglePackProduct = (id) => {
        const idx = state.selectedPackProducts.indexOf(id);
        if (idx > -1) state.selectedPackProducts.splice(idx, 1);
        else state.selectedPackProducts.push(id);
        render();
    };

    window.SR_toggleAssignedPackSelection = (id, limit) => {
        const idx = state.selectedPackProducts.indexOf(id);
        if (idx > -1) {
            state.selectedPackProducts.splice(idx, 1);
        } else {
            if (state.selectedPackProducts.length >= limit) {
                alert(`You can select a maximum of ${limit} products.`);
                return;
            }
            state.selectedPackProducts.push(id);
        }
        render();
    };

    window.SR_togglePackSelection = (packId, prodId, limit) => {
        if (!state.packSelections) state.packSelections = {};
        if (!state.packSelections[packId]) state.packSelections[packId] = [];
        
        const idx = state.packSelections[packId].indexOf(prodId);
        if (idx > -1) {
            state.packSelections[packId].splice(idx, 1);
        } else {
            if (state.packSelections[packId].length >= limit) {
                alert(`You can select a maximum of ${limit} products.`);
                return;
            }
            state.packSelections[packId].push(prodId);
        }
        render();
    };

    window.SR_submit = async () => {
        const btn = document.querySelector('.sr-btn:last-child');
        if (btn) {
            btn.innerHTML = '<i class="material-symbols-outlined spin">refresh</i> Finalizing...';
            btn.disabled = true;
        }

        try {
            const resp = await fetch(`${API_BASE}api/public/reserve/?api_key=${apiKey}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    table_id: state.selectedTable,
                    date: state.date,
                    time: state.time,
                    name: state.name,
                    phone: state.countryCode + state.phone,
                    pack_ids: state.assignedPack ? [...new Set([state.assignedPack.id, ...state.selectedPacks])] : state.selectedPacks,
                    product_ids: [...new Set([
                        ...state.selectedProducts, 
                        ...state.selectedPackProducts,
                        ...(state.packSelections ? Object.values(state.packSelections).flat() : [])
                    ])],
                    total_price: state.lastCalculatedTotal,
                    guests: state.guests
                })
            });
            const data = await resp.json();
            if (data.success || data.status === 'ok') {
                state.step = 4;
            } else {
                alert('Reservation Error: ' + (data.error || 'Please check availability'));
                if (btn) { btn.innerHTML = '<i class="material-symbols-outlined">verified</i> Confirm Reservation'; btn.disabled = false; }
            }
        } catch (e) {
            alert('Connection lost. Please retry.');
            if (btn) { btn.innerHTML = '<i class="material-symbols-outlined">verified</i> Confirm Reservation'; btn.disabled = false; }
        } finally {
            render();
            window.scrollTo({ top: 0, behavior: 'smooth' });
        }
    };

    window.SR_reset = () => {
        state.step = 1;
        state.selectedTable = null;
        state.selectedPacks = [];
        state.selectedProducts = [];
        state.selectedPackProducts = [];
        state.packSelections = {};
        render();
    };

    init();
})();
"""
    js_content = js_content.replace("__API_KEY__", api_key)
    js_content = js_content.replace("__BASE_URL__", base_url)
    js_content = js_content.replace("__PRIMARY__", config.accent_color)
    js_content = js_content.replace("__BACKGROUND__", config.background_color)
    js_content = js_content.replace("__CARD__", config.card_color)
    js_content = js_content.replace("__TEXT__", config.text_color)
    js_content = js_content.replace("__FONT__", config.font_family)
    js_content = js_content.replace("__RADIUS__", config.button_radius)
    
    return HttpResponse(js_content, content_type="application/javascript")
