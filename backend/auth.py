
import os
import hashlib
import secrets
import smtplib
import ssl
from email.message import EmailMessage
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, EmailStr, Field
from pwdlib import PasswordHash

from backend.database import get_connection

# Load environment variables
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

router = APIRouter(prefix="/api/auth", tags=["Authentication"])

password_hash = PasswordHash.recommended()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")


# ============================================================
# JWT CONFIGURATION
# ============================================================

JWT_SECRET = os.getenv("JWT_SECRET")
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))


# ============================================================
# PASSWORD RESET CONFIGURATION
# ============================================================

PASSWORD_RESET_EXPIRE_MINUTES = int(
    os.getenv("PASSWORD_RESET_EXPIRE_MINUTES", "15")
)

FRONTEND_BASE_URL = os.getenv(
    "FRONTEND_BASE_URL",
    "http://127.0.0.1:8000",
).rstrip("/")


# ============================================================
# BREVO SMTP CONFIGURATION
# ============================================================

BREVO_SMTP_HOST = os.getenv("BREVO_SMTP_HOST")
BREVO_SMTP_PORT = int(os.getenv("BREVO_SMTP_PORT", "587"))
BREVO_SMTP_LOGIN = os.getenv("BREVO_SMTP_LOGIN")
BREVO_SMTP_KEY = os.getenv("BREVO_SMTP_KEY")
BREVO_SENDER_EMAIL = os.getenv("BREVO_SENDER_EMAIL")
BREVO_SENDER_NAME = os.getenv("BREVO_SENDER_NAME", "MalariaScope")


def send_password_reset_email(
    recipient_email: str,
    reset_link: str,
):
    """Send a password-reset link using Brevo SMTP."""

    message = EmailMessage()

    message["Subject"] = "Reset your MalariaScope password"
    message["From"] = (
        f"{BREVO_SENDER_NAME} <{BREVO_SENDER_EMAIL}>"
    )
    message["To"] = recipient_email

    message.set_content(
        f"""Hello,

We received a request to reset your MalariaScope password.

Use the following link to reset your password:

{reset_link}

This link expires in {PASSWORD_RESET_EXPIRE_MINUTES} minutes.

If you did not request this, please ignore this email.

Regards,
MalariaScope Team
"""
    )

    with smtplib.SMTP(
        BREVO_SMTP_HOST,
        BREVO_SMTP_PORT,
        timeout=20,
    ) as server:
        server.ehlo()

        server.starttls(
            context=ssl.create_default_context()
        )

        server.ehlo()

        server.login(
            BREVO_SMTP_LOGIN,
            BREVO_SMTP_KEY,
        )

        server.send_message(message)


# ============================================================
# REQUEST MODELS
# ============================================================

class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class ResetPasswordRequest(BaseModel):
    token: str = Field(min_length=20, max_length=256)
    new_password: str = Field(min_length=8, max_length=128)


# ============================================================
# JWT TOKEN
# ============================================================

def create_access_token(user_id: int, role: str) -> str:
    if not JWT_SECRET:
        raise RuntimeError(
            "JWT_SECRET is missing from the .env file"
        )

    now = datetime.now(timezone.utc)

    payload = {
        "sub": str(user_id),
        "role": role,
        "iat": now,
        "exp": now + timedelta(minutes=JWT_EXPIRE_MINUTES),
    }

    return jwt.encode(
        payload,
        JWT_SECRET,
        algorithm=JWT_ALGORITHM,
    )


# ============================================================
# REGISTER
# ============================================================

@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(data: RegisterRequest):
    connection = None

    try:
        connection = get_connection()

        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT id FROM users WHERE email = %s",
                (str(data.email),),
            )

            if cursor.fetchone():
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Email is already registered",
                )

            hashed_password = password_hash.hash(data.password)

            cursor.execute(
                """
                INSERT INTO users (name, email, password_hash, role)
                VALUES (%s, %s, %s, 'user')
                """,
                (
                    data.name.strip(),
                    str(data.email),
                    hashed_password,
                ),
            )

            user_id = cursor.lastrowid

        connection.commit()

        return {
            "message": "Registration successful",
            "user": {
                "id": user_id,
                "name": data.name.strip(),
                "email": str(data.email),
                "role": "user",
            },
        }

    except HTTPException:
        if connection:
            connection.rollback()
        raise

    except Exception as error:
        if connection:
            connection.rollback()

        print(
            "Registration error:",
            type(error).__name__,
            str(error),
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Registration failed",
        ) from error

    finally:
        if connection:
            connection.close()


# ============================================================
# LOGIN
# ============================================================

@router.post("/login")
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    connection = None

    try:
        connection = get_connection()

        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, name, email, password_hash, role, is_active
                FROM users
                WHERE email = %s
                """,
                (form_data.username,),
            )

            user = cursor.fetchone()

        if (
            not user
            or not password_hash.verify(
                form_data.password,
                user["password_hash"],
            )
            or not user["is_active"]
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect email or password, or account is inactive",
                headers={"WWW-Authenticate": "Bearer"},
            )

        token = create_access_token(
            user["id"],
            user["role"],
        )

        return {
            "access_token": token,
            "token_type": "bearer",
            "user": {
                "id": user["id"],
                "name": user["name"],
                "email": user["email"],
                "role": user["role"],
            },
        }

    except HTTPException:
        raise

    except Exception as error:
        print(
            "Login error:",
            type(error).__name__,
            str(error),
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Login failed",
        ) from error

    finally:
        if connection:
            connection.close()


# ============================================================
# CURRENT USER
# ============================================================

def get_current_user(token: str = Depends(oauth2_scheme)):
    if not JWT_SECRET:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="JWT_SECRET is not configured",
        )

    try:
        payload = jwt.decode(
            token,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
        )

        user_id = int(payload["sub"])

    except (
        jwt.InvalidTokenError,
        KeyError,
        TypeError,
        ValueError,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    connection = None

    try:
        connection = get_connection()

        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, name, email, role, is_active
                FROM users
                WHERE id = %s
                """,
                (user_id,),
            )

            user = cursor.fetchone()

        if not user or not user["is_active"]:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User not found or account is inactive",
            )

        return user

    finally:
        if connection:
            connection.close()


@router.get("/me")
def read_me(current_user: dict = Depends(get_current_user)):
    return {"user": current_user}


# ============================================================
# ADMIN AUTHORIZATION
# ============================================================

def require_admin(current_user: dict = Depends(get_current_user)):
    if current_user["role"] != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )

    return current_user


# ============================================================
# FORGOT PASSWORD - EMAIL RESET LINK
# ============================================================

@router.post("/forgot-password")
def forgot_password(data: ForgotPasswordRequest):

    # Check SMTP configuration before processing the request.
    required_settings = [
        BREVO_SMTP_HOST,
        BREVO_SMTP_LOGIN,
        BREVO_SMTP_KEY,
        BREVO_SENDER_EMAIL,
        BREVO_SENDER_NAME,
    ]

    if not all(required_settings):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Password reset email service is not configured",
        )

    connection = None

    try:
        connection = get_connection()

        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT id FROM users WHERE email = %s",
                (str(data.email),),
            )

            user = cursor.fetchone()

            response = {
                "message": (
                    "If the account exists, a password reset "
                    "request has been processed."
                )
            }

            if user:

                # Delete previous outstanding reset tokens.
                cursor.execute(
                    """
                    DELETE FROM password_reset_tokens
                    WHERE user_id = %s
                    """,
                    (user["id"],),
                )

                # Generate a secure random token.
                reset_token = secrets.token_urlsafe(32)

                # Store only the SHA-256 hash in MySQL.
                token_hash = hashlib.sha256(
                    reset_token.encode("utf-8")
                ).hexdigest()

                expires_at = (
                    datetime.now(timezone.utc)
                    + timedelta(
                        minutes=PASSWORD_RESET_EXPIRE_MINUTES
                    )
                ).replace(tzinfo=None)

                cursor.execute(
                    """
                    INSERT INTO password_reset_tokens
                        (user_id, token_hash, expires_at)
                    VALUES (%s, %s, %s)
                    """,
                    (
                        user["id"],
                        token_hash,
                        expires_at,
                    ),
                )

                # Create the frontend reset URL.
                reset_link = (
                    f"{FRONTEND_BASE_URL}"
                    f"/static/forgot-password.html"
                    f"?token={reset_token}"
                )

                # Send the email before committing the token.
                # If sending fails, the database transaction is rolled back.
                send_password_reset_email(
                    str(data.email),
                    reset_link,
                )

        connection.commit()

        return response

    except Exception as error:
        if connection:
            connection.rollback()

        print(
            "Forgot password error:",
            type(error).__name__,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to process the password reset request",
        ) from error

    finally:
        if connection:
            connection.close()


# ============================================================
# RESET PASSWORD
# ============================================================

@router.post("/reset-password")
def reset_password(data: ResetPasswordRequest):
    connection = None

    try:
        token_hash = hashlib.sha256(
            data.token.encode("utf-8")
        ).hexdigest()

        now = datetime.now(timezone.utc).replace(tzinfo=None)

        connection = get_connection()

        with connection.cursor() as cursor:
            # Lock the token row during validation and password update.
            cursor.execute(
                """
                SELECT id, user_id, expires_at, used_at
                FROM password_reset_tokens
                WHERE token_hash = %s
                FOR UPDATE
                """,
                (token_hash,),
            )

            reset_record = cursor.fetchone()

            if (
                not reset_record
                or reset_record["used_at"] is not None
                or reset_record["expires_at"] <= now
            ):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Reset link is invalid, expired, or already used",
                )

            # Hash the new password using the existing scheme.
            hashed_password = password_hash.hash(
                data.new_password
            )

            cursor.execute(
                """
                UPDATE users
                SET password_hash = %s
                WHERE id = %s
                """,
                (
                    hashed_password,
                    reset_record["user_id"],
                ),
            )

            if cursor.rowcount != 1:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Unable to update the account password",
                )

            # Consume the reset token so it cannot be reused.
            cursor.execute(
                """
                UPDATE password_reset_tokens
                SET used_at = %s
                WHERE id = %s AND used_at IS NULL
                """,
                (
                    now,
                    reset_record["id"],
                ),
            )

            if cursor.rowcount != 1:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Reset link is invalid or already used",
                )

        connection.commit()

        return {
            "message": (
                "Password reset successful. Please log in "
                "with your new password."
            )
        }

    except HTTPException:
        if connection:
            connection.rollback()
        raise

    except Exception as error:
        if connection:
            connection.rollback()

        print(
            "Reset password error:",
            type(error).__name__,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to reset the password",
        ) from error

    finally:
        if connection:
            connection.close()
