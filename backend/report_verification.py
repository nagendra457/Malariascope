
import os
import json
import base64
import hashlib
import secrets
import html

from io import BytesIO
from datetime import datetime, timezone

import qrcode

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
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

        # Read JSON back exactly as MySQL stores it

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

        # Calculate hash from stored JSON

        report_hash = calculate_report_hash(
            saved_report_data
        )

        # Update stored hash

        with connection.cursor() as cursor:

            cursor.execute(
                """
                UPDATE report_verifications
                SET report_hash = %s
                WHERE token_hash = %s
                """,
                (report_hash, token_hash)
            )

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
# HTML VERIFICATION PAGE
# ============================================================

def render_verification_page(
    title,
    message,
    status_code=200,
    report=None,
    registered_at=None,
    verified=False
):

    def safe(value):
        return html.escape(str(value))

    def percentage(value):

        try:
            return f"{float(value) * 100:.2f}%"

        except (TypeError, ValueError):
            return "N/A"

    if verified and report:

        label = safe(report.get("label", "Unknown"))

        confidence = percentage(
            report.get("confidence")
        )

        rows = ""

        for prediction in report.get("predictions", []):

            model = safe(
                prediction.get("model", "Unknown model")
            )

            prediction_label = safe(
                prediction.get("label", "Unknown")
            )

            model_confidence = percentage(
                prediction.get("confidence")
            )

            rows += f"""
            <tr>
                <td>{model}</td>
                <td>{prediction_label}</td>
                <td>{model_confidence}</td>
            </tr>
            """

        if not rows:
            rows = """
            <tr>
                <td colspan="3">
                    No model predictions available.
                </td>
            </tr>
            """

        created_at = safe(
            report.get("created_at", "Not available")
        )

        registered = safe(
            registered_at or "Not available"
        )

        disclaimer = safe(
            report.get(
                "disclaimer",
                "Research and educational use only. "
                "Not a clinically validated diagnosis."
            )
        )

        result_section = f"""
        <div class="result-card">

            <div class="section-label">
                CLASSIFICATION RESULT
            </div>

            <div class="result-label">
                {label}
            </div>

            <div class="confidence">
                {confidence}
            </div>

            <div class="muted">
                Overall model confidence
            </div>

        </div>

        <div class="section">

            <h2>Model prediction analysis</h2>

            <div class="table-wrap">

                <table>

                    <thead>
                        <tr>
                            <th>Deep learning model</th>
                            <th>Prediction</th>
                            <th>Confidence</th>
                        </tr>
                    </thead>

                    <tbody>
                        {rows}
                    </tbody>

                </table>

            </div>

        </div>

        <div class="section details">

            <h2>Report information</h2>

            <div class="detail-row">
                <span>Report generated</span>
                <strong>{created_at}</strong>
            </div>

            <div class="detail-row">
                <span>Registered in database</span>
                <strong>{registered}</strong>
            </div>

            <div class="detail-row">
                <span>Integrity verification</span>
                <strong class="green">Passed</strong>
            </div>

        </div>

        <div class="disclaimer">

            <strong>Important medical disclaimer</strong>

            <p>{disclaimer}</p>

            <p>
                This AI-generated result is intended for
                research and educational purposes. It is
                not a substitute for professional medical
                examination, laboratory confirmation or
                clinical diagnosis.
            </p>

        </div>
        """

        status_text = "REPORT AUTHENTICITY CONFIRMED"
        status_class = "verified"
        status_icon = "✓"

    else:

        result_section = """
        <div class="failure-card">

            <div class="failure-icon">!</div>

            <h2>Verification unsuccessful</h2>

            <p>
                This report could not be verified.
                The verification link may be invalid,
                unavailable or the report integrity
                check may have failed.
            </p>

            <p>
                Please contact the report issuer
                for assistance.
            </p>

        </div>
        """

        status_text = "VERIFICATION FAILED"
        status_class = "failed"
        status_icon = "!"

    page = f"""
    <!DOCTYPE html>
    <html lang="en">

    <head>

        <meta charset="UTF-8">

        <meta name="viewport"
              content="width=device-width, initial-scale=1.0">

        <meta name="theme-color" content="#102a43">

        <title>{safe(title)} | MalariaScope</title>

        <style>

            * {{
                box-sizing: border-box;
            }}

            body {{
                margin: 0;
                background: #f3f6fa;
                color: #243447;
                font-family: Arial, Helvetica, sans-serif;
                line-height: 1.6;
            }}

            .header {{
                background: #102a43;
                color: white;
                padding: 26px 20px;
            }}

            .header-inner {{
                max-width: 900px;
                margin: auto;
            }}

            .brand {{
                font-size: 23px;
                font-weight: 700;
                letter-spacing: .3px;
            }}

            .brand span {{
                color: #55d6be;
            }}

            .subtitle {{
                color: #cbd9e6;
                font-size: 13px;
                margin-top: 5px;
            }}

            .container {{
                max-width: 900px;
                margin: 32px auto;
                padding: 0 16px;
            }}

            .card {{
                background: white;
                border-radius: 18px;
                padding: 28px;
                box-shadow: 0 8px 30px
                    rgba(16, 42, 67, .07);
            }}

            .status {{
                display: flex;
                align-items: center;
                gap: 14px;
                padding: 16px;
                border-radius: 12px;
                margin-bottom: 25px;
            }}

            .verified {{
                background: #e8f7ef;
                color: #147a45;
            }}

            .failed {{
                background: #fff0ef;
                color: #b42318;
            }}

            .status-icon {{
                width: 43px;
                height: 43px;
                border-radius: 50%;
                background: white;
                display: grid;
                place-items: center;
                font-size: 24px;
                font-weight: bold;
                flex-shrink: 0;
            }}

            .status strong {{
                display: block;
                font-size: 14px;
            }}

            .status small {{
                font-size: 12px;
            }}

            .section-label {{
                font-size: 11px;
                font-weight: bold;
                letter-spacing: 1.3px;
                color: #64748b;
            }}

            .result-card {{
                background: #f0f7f8;
                border: 1px solid #d9ebeb;
                border-radius: 14px;
                padding: 24px;
                margin-bottom: 28px;
            }}

            .result-label {{
                font-size: 30px;
                font-weight: 750;
                color: #102a43;
                margin-top: 8px;
                overflow-wrap: anywhere;
            }}

            .confidence {{
                font-size: 34px;
                font-weight: 750;
                color: #119477;
                margin-top: 4px;
            }}

            .muted {{
                color: #64748b;
                font-size: 13px;
            }}

            .section {{
                margin-top: 28px;
            }}

            h2 {{
                font-size: 18px;
                color: #102a43;
                margin: 0 0 16px;
            }}

            .table-wrap {{
                overflow-x: auto;
            }}

            table {{
                width: 100%;
                border-collapse: collapse;
                font-size: 13px;
                min-width: 440px;
            }}

            th {{
                text-align: left;
                background: #f1f5f9;
                color: #475569;
                font-size: 11px;
                text-transform: uppercase;
                letter-spacing: .5px;
            }}

            th, td {{
                padding: 14px 12px;
                border-bottom: 1px solid #e8edf2;
            }}

            td:last-child {{
                font-weight: bold;
                color: #12816d;
            }}

            .details {{
                border-top: 1px solid #e8edf2;
                padding-top: 24px;
            }}

            .detail-row {{
                display: flex;
                justify-content: space-between;
                gap: 15px;
                padding: 11px 0;
                border-bottom: 1px solid #edf0f4;
                font-size: 13px;
            }}

            .detail-row span {{
                color: #64748b;
            }}

            .detail-row strong {{
                text-align: right;
                overflow-wrap: anywhere;
            }}

            .green {{
                color: #12804a;
            }}

            .disclaimer {{
                margin-top: 28px;
                padding: 18px;
                background: #fff8e8;
                border: 1px solid #f3e3b9;
                border-radius: 12px;
                font-size: 13px;
            }}

            .disclaimer strong {{
                color: #815b12;
            }}

            .disclaimer p {{
                color: #6b5a36;
                margin-bottom: 0;
            }}

            .failure-card {{
                text-align: center;
                padding: 35px 12px;
            }}

            .failure-icon {{
                margin: auto auto 18px;
                width: 58px;
                height: 58px;
                display: grid;
                place-items: center;
                background: #fff0ef;
                color: #b42318;
                border-radius: 50%;
                font-size: 30px;
                font-weight: bold;
            }}

            .failure-card p {{
                color: #64748b;
                font-size: 14px;
            }}

            footer {{
                text-align: center;
                color: #8190a2;
                font-size: 12px;
                padding: 25px 10px;
            }}

            @media(max-width: 600px) {{

                .container {{
                    margin: 18px auto;
                }}

                .card {{
                    padding: 19px;
                }}

                .result-label {{
                    font-size: 25px;
                }}

                .confidence {{
                    font-size: 30px;
                }}

                .detail-row {{
                    flex-direction: column;
                    gap: 3px;
                }}

                .detail-row strong {{
                    text-align: left;
                }}

            }}

        </style>

    </head>

    <body>

        <header class="header">

            <div class="header-inner">

                <div class="brand">
                    <span>✚</span> MalariaScope
                </div>

                <div class="subtitle">
                    Deep Learning-Based Malaria
                    Classification Framework
                </div>

            </div>

        </header>

        <main class="container">

            <div class="card">

                <div class="status {status_class}">

                    <div class="status-icon">
                        {status_icon}
                    </div>

                    <div>

                        <strong>{status_text}</strong>

                        <small>{safe(message)}</small>

                    </div>

                </div>

                {result_section}

            </div>

        </main>

        <footer>
            MalariaScope · Digital Report Verification
            <br>
            Research and educational use only
        </footer>

    </body>

    </html>
    """

    return HTMLResponse(
        content=page,
        status_code=status_code
    )


# ============================================================
# PUBLIC REPORT VERIFICATION
# ============================================================

@router.get("/verify/{token}")
def verify_report(token: str, request: Request):

    connection = None

    wants_html = "text/html" in request.headers.get(
        "accept", ""
    ).lower()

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

            if wants_html:
                return render_verification_page(
                    "Invalid Report",
                    "No matching verification record was found.",
                    status_code=404
                )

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

        registered_at = (
            record["created_at"].isoformat()
            if record["created_at"]
            else None
        )

        result = {
            "valid": valid,
            "status": (
                "verified"
                if valid
                else "integrity_check_failed"
            ),
            "report": report_data if valid else None,
            "registered_at": registered_at
        }

        # Browser request: return HTML

        if wants_html:

            if valid:
                return render_verification_page(
                    "Verified Report",
                    "The stored report passed its integrity check.",
                    report=report_data,
                    registered_at=registered_at,
                    verified=True
                )

            return render_verification_page(
                "Verification Failed",
                "The report integrity check did not pass.",
                status_code=409
            )

        # API request: preserve existing JSON response

        return result

    except HTTPException as error:

        if wants_html:
            return render_verification_page(
                "Verification Error",
                error.detail,
                status_code=error.status_code
            )

        raise

    except Exception as error:

        print(
            "Report verification error:",
            type(error).__name__,
            str(error)
        )

        if wants_html:
            return render_verification_page(
                "Verification Unavailable",
                "Report verification is temporarily unavailable.",
                status_code=500
            )

        raise HTTPException(
            status_code=500,
            detail="Report verification is temporarily unavailable."
        ) from error

    finally:

        if connection:
            connection.close()
