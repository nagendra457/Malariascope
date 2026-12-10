
import os
import json
import base64
import hashlib
import secrets
from io import BytesIO
from datetime import datetime, timezone

import qrcode

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from backend.database import get_connection
from backend.auth import get_current_user


router = APIRouter(
    prefix="/api/reports",
    tags=["Report Verification"]
)

PUBLIC_BASE_URL = os.getenv(
    "PUBLIC_BASE_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


# ============================================================
# DATABASE
# ============================================================

def ensure_verification_table(connection):

    with connection.cursor() as cursor:
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS report_verifications (
                id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
                user_id INT NOT NULL,
                token_hash CHAR(64) NOT NULL UNIQUE,
                report_hash CHAR(64) NOT NULL,
                report_data JSON NOT NULL,
                created_at TIMESTAMP NOT NULL
                    DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_verification_user (user_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """)


# ============================================================
# REQUEST MODEL
# ============================================================

class PredictionSummary(BaseModel):

    model: str = Field(min_length=1, max_length=80)

    label: str = Field(min_length=1, max_length=50)

    confidence: float | None = Field(
        default=None,
        ge=0,
        le=1
    )


class ReportRegistration(BaseModel):

    label: str = Field(min_length=1, max_length=50)

    confidence: float = Field(ge=0, le=1)

    predictions: list[PredictionSummary] = Field(
        default_factory=list,
        max_length=10
    )


# ============================================================
# HASHING
# ============================================================

def calculate_report_hash(report_data):

    canonical = json.dumps(
        report_data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False
    )

    return hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()


# ============================================================
# REGISTER REPORT AND GENERATE QR
# ============================================================

@router.post("/verification")
def register_report(
    data: ReportRegistration,
    current_user: dict = Depends(get_current_user)
):

    connection = None

    try:

        created_at = datetime.now(
            timezone.utc
        ).isoformat()

        report_data = {
            "label": data.label,
            "confidence": data.confidence,
            "predictions": [
                prediction.model_dump(exclude_none=True)
                for prediction in data.predictions
            ],
            "created_at": created_at,
            "disclaimer": (
                "Research and educational use only. "
                "Not a clinically validated diagnosis."
            )
        }

        report_hash = calculate_report_hash(
            report_data
        )

        token = secrets.token_urlsafe(32)

        token_hash = hashlib.sha256(
            token.encode("utf-8")
        ).hexdigest()

        verification_url = (
            f"{PUBLIC_BASE_URL}/api/reports/verify/{token}"
        )

        # Generate QR code

        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=8,
            border=4
        )

        qr.add_data(verification_url)
        qr.make(fit=True)

        image = qr.make_image(
            fill_color="black",
            back_color="white"
        )

        buffer = BytesIO()
        image.save(buffer, format="PNG")

        qr_base64 = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        # Database connection

        connection = get_connection()

        ensure_verification_table(connection)

        # Initial registration

        with connection.cursor() as cursor:

            cursor.execute(
                """
                INSERT INTO report_verifications
                (
                    user_id,
                    token_hash,
                    report_hash,
                    report_data
                )
                VALUES (%s, %s, %s, %s)
                """,
                (
                    current_user["id"],
                    token_hash,
                    report_hash,
                    json.dumps(report_data)
                )
            )

        # IMPORTANT:
        # Read JSON back exactly as MySQL stores it.

        with connection.cursor() as cursor:

            cursor.execute(
                """
                SELECT report_data
                FROM report_verifications
                WHERE token_hash = %s
                """,
                (token_hash,)
            )

            saved_record = cursor.fetchone()

        if not saved_record:
            raise RuntimeError(
                "Could not retrieve the registered report."
            )

        saved_report_data = saved_record["report_data"]

        if isinstance(saved_report_data, bytes):
            saved_report_data = saved_report_data.decode("utf-8")

        if isinstance(saved_report_data, str):
            saved_report_data = json.loads(saved_report_data)

        # Calculate hash from the stored JSON

        report_hash = calculate_report_hash(
            saved_report_data
        )

        # Update the stored hash

        with connection.cursor() as cursor:

            cursor.execute(
                """
                UPDATE report_verifications
                SET report_hash = %s
                WHERE token_hash = %s
                """,
                (report_hash, token_hash)
            )

        # Commit registration and corrected hash together

        connection.commit()

        return {
            "success": True,
            "verification_url": verification_url,
            "qr_code": (
                "data:image/png;base64,"
                + qr_base64
            ),
            "report_hash": report_hash,
            "created_at": created_at
        }

    except Exception as error:

        if connection:
            connection.rollback()

        print(
            "Report verification registration error:",
            type(error).__name__,
            str(error)
        )

        raise HTTPException(
            status_code=500,
            detail="Could not register report verification."
        ) from error

    finally:

        if connection:
            connection.close()


# ============================================================
# PUBLIC REPORT VERIFICATION
# ============================================================

@router.get("/verify/{token}")
def verify_report(token: str):

    connection = None

    try:

        token_hash = hashlib.sha256(
            token.encode("utf-8")
        ).hexdigest()

        connection = get_connection()

        ensure_verification_table(connection)

        with connection.cursor() as cursor:

            cursor.execute(
                """
                SELECT report_hash, report_data, created_at
                FROM report_verifications
                WHERE token_hash = %s
                """,
                (token_hash,)
            )

            record = cursor.fetchone()

        if not record:
            raise HTTPException(
                status_code=404,
                detail="Verification record not found."
            )

        report_data = record["report_data"]

        if isinstance(report_data, bytes):
            report_data = report_data.decode("utf-8")

        if isinstance(report_data, str):
            report_data = json.loads(report_data)

        # Recalculate hash from stored report data

        calculated_hash = calculate_report_hash(
            report_data
        )

        # Compare stored and calculated hashes

        valid = secrets.compare_digest(
            record["report_hash"],
            calculated_hash
        )

        return {
            "valid": valid,
            "status": (
                "verified"
                if valid
                else "integrity_check_failed"
            ),
            "report": report_data if valid else None,
            "registered_at": (
                record["created_at"].isoformat()
                if record["created_at"]
                else None
            )
        }

    except HTTPException:
        raise

    except Exception as error:

        print(
            "Report verification error:",
            type(error).__name__,
            str(error)
        )

        raise HTTPException(
            status_code=500,
            detail="Report verification is temporarily unavailable."
        ) from error

    finally:

        if connection:
            connection.close()