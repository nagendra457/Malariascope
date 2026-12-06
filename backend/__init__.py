
from backend.database import get_connection


def create_users_table(connection):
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
            ) ENGINE=InnoDB
        """)

    print("Users table created successfully!")


def create_password_reset_tokens_table(connection):
    with connection.cursor() as cursor:
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS password_reset_tokens (
                id INT AUTO_INCREMENT PRIMARY KEY,
                user_id INT NOT NULL,
                token_hash VARCHAR(255) NOT NULL UNIQUE,
                expires_at DATETIME NOT NULL,
                used_at DATETIME NULL,
                FOREIGN KEY (user_id) REFERENCES users(id)
                    ON DELETE CASCADE
            ) ENGINE=InnoDB
        """)

    print("Password reset tokens table created successfully!")


def initialize_database():
    connection = None

    try:
        connection = get_connection()

        create_users_table(connection)
        create_password_reset_tokens_table(connection)

        connection.commit()
        print("Database initialization completed!")

    except Exception as error:
        if connection:
            connection.rollback()

        print("Database initialization failed:")
        print(type(error).__name__, error)

        raise

    finally:
        if connection:
            connection.close()


if __name__ == "__main__":
    initialize_database()
