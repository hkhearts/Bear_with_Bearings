"""WebSocket endpoint streaming chronological simulation updates without duplicate inference."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.routes.experiment_routes import REPLAY_MANAGER


router = APIRouter(tags=["websocket"])


@router.websocket("/ws/simulation/{session_id}")
async def simulation_websocket(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()
    try:
        session = REPLAY_MANAGER.get_session(session_id)
    except KeyError:
        await websocket.send_json({"type": "error", "error": f"Session {session_id!r} not found"})
        await websocket.close(code=1008)
        return

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=32)

    async def _on_update(payload: dict[str, Any]) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        await queue.put(payload)

    session.subscribe(_on_update)
    try:
        # Send authoritative snapshot immediately on connect/reconnect without re-running inference
        await websocket.send_json({"type": "initial_sync", "session": session.get_state_summary()})

        async def _sender() -> None:
            while True:
                msg = await queue.get()
                await websocket.send_json(msg)

        async def _receiver() -> None:
            while True:
                text = await websocket.receive_text()
                if text == "ping":
                    await websocket.send_json({"type": "pong"})

        sender_task = asyncio.create_task(_sender())
        recv_task = asyncio.create_task(_receiver())
        done, pending = await asyncio.wait(
            [sender_task, recv_task], return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
        for task in done:
            exc = task.exception()
            if exc and not isinstance(exc, WebSocketDisconnect):
                raise exc
    except WebSocketDisconnect:
        pass
    finally:
        session.unsubscribe(_on_update)
