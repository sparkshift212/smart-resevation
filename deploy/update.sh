#!/bin/bash
# ============================================================
# Smart Reserve — Update Script (after git push)
# Run on VPS: bash deploy/update.sh
# ============================================================

set -e

echo "🔄 Updating Smart Reserve..."

cd /var/www/smart_reserve

# Pull latest code
git pull origin main

# Activate venv
source .venv/bin/activate

# Install new dependencies if any
pip install -r requirements.txt

# Django operations
python manage.py collectstatic --noinput
python manage.py migrate

# Restart Gunicorn
supervisorctl restart smart_reserve

echo "✅ Update complete! App restarted."
