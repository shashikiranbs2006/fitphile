"""Real-time WebSocket endpoint for streaming pose landmarks and receiving telemetry."""

import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from backend.schemas import LandmarkFrame
from trackers.registry import create_tracker

logger = logging.getLogger(__name__)
router = APIRouter(tags=["websocket"])


@router.websocket("/ws/workout/{exercise}")
async def workout_ws(websocket: WebSocket, exercise: str) -> None:
    """
    Full-duplex WebSocket stream for a single workout session.
    Each connection owns an isolated tracker instance (no shared global state).
    """
    try:
        tracker = create_tracker(exercise)
    except ValueError:
        await websocket.close(code=1008, reason=f"Unsupported exercise: {exercise}")
        return

    await websocket.accept()
    try:
        while True:
            raw = await websocket.receive_json()

            if isinstance(raw, dict) and raw.get("action") == "reset":
                tracker.reset()
                await websocket.send_json({
                    "type": "reset",
                    "exercise": tracker.name,
                    "count": 0,
                    "state": tracker.state,
                    "feedback": tracker.feedback,
                })
                continue

            try:
                frame = LandmarkFrame.model_validate(raw)
            except ValidationError as exc:
                await websocket.send_json({"type": "error", "detail": str(exc)})
                continue

            ts_s = frame.timestamp_ms / 1000.0 if frame.timestamp_ms is not None else None
            telemetry = tracker.process_landmarks(frame.landmarks, timestamp_s=ts_s)
            await websocket.send_json({"type": "telemetry", **telemetry.to_dict()})

    except WebSocketDisconnect:
        logger.debug("WebSocket disconnected for exercise=%s", exercise)
