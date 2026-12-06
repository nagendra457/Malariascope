
from backend.database import get_connection


def create_users_table():
    connection = None

    try:
        connection = get_connection()

        with connection.cursor() as cursor:
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    name VARCHAR(100) NOT NULL,
                    email VARCHAR(255) NOT NULL UNIQUE,
                    password_hash VARCHAR(255) NOT NULL,
                    role ENUM('user', 'admin') NOT NULL DEFAULT 'user',
                    is_active BOOLEAN NOT NULL DEFAULT TRUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

        connection.commit()
        print("Users table created successfully!")

    except Exception as error:
        if connection:
            connection.rollback()
        print("Failed to create users table:")
        print(type(error).__name__, error)

    finally:
        if connection:
            connection.close()


if __name__ == "__main__":
    create_users_table()
