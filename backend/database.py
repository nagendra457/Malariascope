
import os
from pathlib import Path

import pymysql
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def get_connection():
    db_host = os.getenv("DB_HOST", "127.0.0.1")

    connection_options = {
        "host": db_host,
        "port": int(os.getenv("DB_PORT", "3306")),
        "user": os.getenv("DB_USER"),
        "password": os.getenv("DB_PASSWORD"),
        "database": os.getenv("DB_NAME", "malariascope_db"),
        "charset": "utf8mb4",
        "cursorclass": pymysql.cursors.DictCursor,
        "connect_timeout": 10,
        "autocommit": False,
    }

    # Enable TLS certificate verification for remote databases.
    if db_host != "127.0.0.1" and db_host != "localhost":
        ca_path = os.getenv(
            "DB_SSL_CA",
            str(PROJECT_ROOT / "certs" / "isrgrootx1.pem"),
        )

        connection_options.update({
            "ssl_ca": ca_path,
            "ssl_verify_cert": True,
            "ssl_verify_identity": True,
        })

    return pymysql.connect(**connection_options)
