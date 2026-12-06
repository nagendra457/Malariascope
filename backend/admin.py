
from fastapi import APIRouter, Depends

from backend.auth import require_admin
from backend.database import get_connection

router = APIRouter(
    prefix="/api/admin",
    tags=["Admin"],
)


@router.get("/users")
def list_users(admin: dict = Depends(require_admin)):
    connection = None

    try:
        connection = get_connection()

        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT id, name, email, role, is_active, created_at
                FROM users
                ORDER BY id
            """)
            users = cursor.fetchall()

        return {
            "message": "Admin access granted",
            "admin": admin["email"],
            "users": users,
        }

    finally:
        if connection:
            connection.close()
