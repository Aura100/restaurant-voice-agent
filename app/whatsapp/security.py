import hashlib
import hmac


class WebhookVerificationError(ValueError):
    """Raised when Meta webhook challenge or X-Hub-Signature-256 validation fails."""


def verify_webhook_challenge(
    *,
    mode: str | None,
    verify_token: str | None,
    challenge: str | None,
    expected_token: str,
) -> str:
    """Validate Meta GET webhook subscription verification handshake."""
    if mode != "subscribe":
        raise WebhookVerificationError("Invalid hub.mode; expected 'subscribe'.")
    if not expected_token or not verify_token:
        raise WebhookVerificationError("Missing webhook verify token.")
    if not hmac.compare_digest(verify_token, expected_token):
        raise WebhookVerificationError("Webhook verify token mismatch.")
    return challenge or ""


def compute_hub_signature_256(app_secret: str, raw_body: bytes) -> str:
    digest = hmac.new(app_secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_hub_signature_256(
    *,
    app_secret: str,
    raw_body: bytes,
    signature_header: str | None,
) -> bool:
    """Verify Meta X-Hub-Signature-256 header using constant-time HMAC-SHA256."""
    if not app_secret:
        # Signature enforcement is optional in local dev when WHATSAPP_APP_SECRET is unset
        return True
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = compute_hub_signature_256(app_secret, raw_body)
    return hmac.compare_digest(signature_header.strip(), expected)
