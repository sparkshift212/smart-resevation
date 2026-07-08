#!/bin/bash
# ============================================================
# Smart Reserve — Nginx Configuration
# Run as root: bash setup_nginx.sh YOUR_DOMAIN_OR_IP
# Example: bash setup_nginx.sh 123.456.789.0
# ============================================================

DOMAIN=${1:-"YOUR_VPS_IP"}

echo "Setting up Nginx for: $DOMAIN"

cat > /etc/nginx/sites-available/smart_reserve <<NGINXCONF
server {
    listen 80;
    server_name $DOMAIN;

    # Static files
    location /static/ {
        alias /var/www/smart_reserve/staticfiles/;
        expires 30d;
        add_header Cache-Control "public, immutable";
    }

    # Media files (uploaded images, floor plans)
    location /media/ {
        alias /var/www/smart_reserve/media/;
        expires 7d;
    }

    # Django app via Gunicorn
    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_read_timeout 120s;  # Important for AI detection (slow)
        client_max_body_size 20M; # For image uploads
    }
}
NGINXCONF

# Enable site
ln -sf /etc/nginx/sites-available/smart_reserve /etc/nginx/sites-enabled/
rm -f /etc/nginx/sites-enabled/default

# Test and reload
nginx -t && systemctl reload nginx

echo ""
echo "✅ Nginx configured!"
echo ""
echo "Optional — Add FREE SSL with Let's Encrypt:"
echo "  certbot --nginx -d $DOMAIN"
