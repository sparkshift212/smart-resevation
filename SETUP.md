# Smart Reserve — Setup Commands
# Run these in your terminal from inside: c:\Users\Welcome Said\Desktop\smart_reserve

# 1. Activate virtual environment
.venv\Scripts\activate

# 2. Install Python dependencies (includes django-filter added in Phase 2)
pip install -r requirements.txt

# 3. Create your .env file (copy the example then edit your DB password)
copy .env.example .env

# 4. Make sure PostgreSQL is running and the database exists:
#    Open psql or pgAdmin and run:
#    CREATE DATABASE smart_reserve;

# 5. Generate migration files from the models
python manage.py makemigrations reservations

# 6. Apply migrations to the database
python manage.py migrate

# 7. Create a superuser for the admin panel
python manage.py createsuperuser

# 8. Start the development server
python manage.py runserver

# Then open: http://127.0.0.1:8000/admin/
