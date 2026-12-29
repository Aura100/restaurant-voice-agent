"""Steps 5–6: Meta WhatsApp Cloud API webhooks, Calling API signaling, and aiortc WebRTC bridge."""

from app.whatsapp.call_manager import ActiveWhatsAppCall, WhatsAppCallManager
from app.whatsapp.client import (
    DryRunWhatsAppCloudClient,
    WhatsAppCloudClient,
    WhatsAppSignalingClient,
    build_whatsapp_client,
    format_order_whatsapp_receipt,
)
from app.whatsapp.schemas import (
    WhatsAppCallEvent,
    WhatsAppContact,
    WhatsAppIncomingMessage,
    WhatsAppSDPSession,
    WhatsAppWebhookPayload,
    build_simulated_call_connect_webhook,
    build_simulated_call_terminate_webhook,
)
from app.whatsapp.security import (
    WebhookVerificationError,
    compute_hub_signature_256,
    verify_hub_signature_256,
    verify_webhook_challenge,
)
from app.whatsapp.webrtc import (
    AgentOutboundAudioTrack,
    WhatsAppWebRTCSession,
    extract_pcm16_mono_from_av_frame,
)

__all__ = [
    "ActiveWhatsAppCall",
    "AgentOutboundAudioTrack",
    "DryRunWhatsAppCloudClient",
    "WebhookVerificationError",
    "WhatsAppCallEvent",
    "WhatsAppCallManager",
    "WhatsAppCloudClient",
    "WhatsAppContact",
    "WhatsAppIncomingMessage",
    "WhatsAppSDPSession",
    "WhatsAppSignalingClient",
    "WhatsAppWebRTCSession",
    "WhatsAppWebhookPayload",
    "build_simulated_call_connect_webhook",
    "build_simulated_call_terminate_webhook",
    "build_whatsapp_client",
    "compute_hub_signature_256",
    "extract_pcm16_mono_from_av_frame",
    "format_order_whatsapp_receipt",
    "verify_hub_signature_256",
    "verify_webhook_challenge",
]
