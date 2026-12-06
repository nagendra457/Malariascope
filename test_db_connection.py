
from backend.database import get_connection

connection = None

try:
    connection = get_connection()

    with connection.cursor() as cursor:
        cursor.execute("SELECT DATABASE() AS database_name")
        result = cursor.fetchone()

    print("Database connection successful!")
    print("Connected database:", result["database_name"])

except Exception as error:
    print("Database connection failed:")
    print(type(error).__name__, error)

finally:
    if connection:
        connection.close()
