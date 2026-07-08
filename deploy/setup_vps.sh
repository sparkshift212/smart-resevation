#!/bin/bash
# ============================================================
# Smart Reserve — VPS Setup Script (Ubuntu 22.04)
# Run as root: bash setup_vps.sh
# ============================================================

set -e  # Stop on error

echo "=========================================="
echo "  Smart Reserve — VPS Setup"
echo "=========================================="

# ─── 1. Update system ─────────────────────────────────────
echo "[1/9] Updating system..."
apt update && apt upgrade -y

# ─── 2. Install dependencies ──────────────────────────────
echo "[2/9] Installing system packages..."
apt install -y \
    python3 python3-pip python3-venv \
    nginx \
    mysql-server libmysqlclient-dev \
    git curl \
    libgl1-mesa-glx libglib2.0-0 \
    supervisor \
    certbot python3-certbot-nginx

# ─── 3. Create app user ───────────────────────────────────
echo "[3/9] Creating app user..."
id -u smartreserve &>/dev/null || useradd -m -s /bin/bash smartreserve

# ─── 4. Clone project ─────────────────────────────────────
echo "[4/9] Cloning project..."
mkdir -p /var/www
cd /var/www
if [ ! -d "smart_reserve" ]; then
    git clone https://github.com/sparkshift212/resevation.git smart_reserve
fi
chown -R smartreserve:smartreserve /var/www/smart_reserve

# ─── 5. Setup Python venv ─────────────────────────────────
echo "[5/9] Setting up Python virtual environment..."
cd /var/www/smart_reserve
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install gunicorn ultralytics  # YOLOv8

# ─── 6. Setup MySQL ───────────────────────────────────────
echo "[6/9] Setting up MySQL database..."
echo "  --> Please enter MySQL root password when prompted"
mysql -u root -p <<EOF
CREATE DATABASE IF NOT EXISTS smart_reserve CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER IF NOT EXISTS 'smartreserve'@'localhost' IDENTIFIED BY 'CHANGE_THIS_PASSWORD';
GRANT ALL PRIVILEGES ON smart_reserve.* TO 'smartreserve'@'localhost';
FLUSH PRIVILEGES;
EOF

echo ""
echo "[7/9] Creating .env file..."
echo "  --> Edit /var/www/smart_reserve/.env after this script!"

cat > /var/www/smart_reserve/.env <<'ENVFILE'
SECRET_KEY=CHANGE_THIS_TO_A_RANDOM_SECRET_KEY
DEBUG=False
ALLOWED_HOSTS=YOUR_VPS_IP,yourdomain.com

DB_NAME=smart_reserve
DB_USER=smartreserve
DB_PASSWORD=CHANGE_THIS_PASSWORD
DB_HOST=127.0.0.1
DB_PORT=3306

AI_DETECTION_MODE=smart
TABLE_SEG_MODEL=yolov8s-seg.pt
ENVFILE

# ─── 8. Django setup ──────────────────────────────────────
echo "[8/9] Running Django setup..."
source .venv/bin/activate
python manage.py collectstatic --noinput
python manage.py migrate

# ─── 9. Setup Gunicorn via Supervisor ────────────────────
echo "[9/9] Setting up Gunicorn + Supervisor..."

cat > /etc/supervisor/conf.d/smart_reserve.conf <<'SUPERVISORCONF'
[program:smart_reserve]
command=/var/www/smart_reserve/.venv/bin/gunicorn smart_reserve.wsgi:application --workers 3 --bind 127.0.0.1:8000 --timeout 120
directory=/var/www/smart_reserve
user=smartreserve
autostart=true
autorestart=true
stderr_logfile=/var/log/smart_reserve/gunicorn.err.log
stdout_logfile=/var/log/smart_reserve/gunicorn.out.log
environment=DJANGO_SETTINGS_MODULE="smart_reserve.settings"
SUPERVISORCONF

mkdir -p /var/log/smart_reserve
chown smartreserve:smartreserve /var/log/smart_reserve

supervisorctl reread
supervisorctl update
supervisorctl start smart_reserve

echo ""
echo "=========================================="
echo "  ✅ Setup DONE!"
echo "  --> Now configure Nginx: bash setup_nginx.sh"
echo "=========================================="
