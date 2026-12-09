from typing import TypedDict, Optional, List


class AlertState(TypedDict, total=False):
    image_path: Optional[str]
    location: Optional[str]
    mock_class: Optional[str]
    mock_confidence: Optional[float]
    incident_detected: bool
    incident_type: Optional[str]
    confidence: float
    detections: List[dict]
    impact: dict
    severity: str
    recommendation: dict
    requires_human_review: bool
    message: str
    mock: bool
    telegram_status: str
    sheets_status: str
    n8n_status: str
