"""
BOA — Servidor WebSocket de telemetría (no bloquea el bucle de video).
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

try:
    import websockets
    from websockets.server import WebSocketServerProtocol
except ImportError:  # pragma: no cover
    websockets = None
    WebSocketServerProtocol = object  # type: ignore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TelemetryPayload:
    pitch: float
    yaw: float
    roll: float
    upper_left: bool
    upper_right: bool
    lower_left: bool
    lower_right: bool
    hand_block: bool
    profile_id: str = "ADULTO"
    confidence: float = 0.0
    fdi_active: tuple[int, ...] = ()
    quadrant_evidence: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pose": {
                "pitch": round(self.pitch, 2),
                "yaw": round(self.yaw, 2),
                "roll": round(self.roll, 2),
            },
            "dental_state": {
                "upper_left": self.upper_left,
                "upper_right": self.upper_right,
                "lower_left": self.lower_left,
                "lower_right": self.lower_right,
            },
            "hand_block": self.hand_block,
            "profile_id": self.profile_id,
            "confidence": round(self.confidence, 3),
            "fdi_active": list(self.fdi_active),
            "quadrant_evidence": {
                k: round(v, 4) for k, v in self.quadrant_evidence.items()
            },
        }


class BoaTelemetryServer:
    """
    Emite JSON por WebSocket en cada frame.

    Si no hay clientes o falla la red, publish() retorna sin bloquear.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        self._host = host
        self._port = port
        self._clients: Set[WebSocketServerProtocol] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._server = None
        self._started = False
        self._ready = threading.Event()

    @property
    def url(self) -> str:
        return f"ws://{self._host}:{self._port}"

    def start(self) -> bool:
        if websockets is None:
            logger.warning("websockets no instalado; telemetria desactivada.")
            return False
        if self._started:
            return True

        self._thread = threading.Thread(target=self._run_loop, name="boa-ws", daemon=False)
        self._thread.start()
        if not self._ready.wait(timeout=3.0):
            logger.warning("WebSocket no listo en 3s; telemetria puede fallar.")
        self._started = True
        return True

    def _run_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._main())
        except Exception as exc:
            logger.warning("Servidor WebSocket detenido: %s", exc)
        finally:
            pending = asyncio.all_tasks(self._loop)
            for task in pending:
                task.cancel()
            if pending:
                try:
                    self._loop.run_until_complete(
                        asyncio.gather(*pending, return_exceptions=True)
                    )
                except Exception:
                    pass
            try:
                self._loop.run_until_complete(self._loop.shutdown_asyncgens())
            except Exception:
                pass
            self._loop.close()

    async def _main(self) -> None:
        assert websockets is not None

        async def handler(websocket: WebSocketServerProtocol) -> None:
            self._clients.add(websocket)
            try:
                await websocket.wait_closed()
            except Exception:
                pass
            finally:
                self._clients.discard(websocket)

        self._server = await websockets.serve(
            handler, self._host, self._port, ping_interval=None,
        )
        logger.info("WebSocket BOA en %s", self.url)
        self._ready.set()
        try:
            await self._server.wait_closed()
        except asyncio.CancelledError:
            pass

    def publish(self, payload: TelemetryPayload) -> None:
        if not self._started or self._loop is None:
            return
        try:
            asyncio.run_coroutine_threadsafe(
                self._broadcast(payload.to_dict()),
                self._loop,
            )
        except Exception as exc:
            logger.debug("publish omitido: %s", exc)

    async def _broadcast(self, data: Dict[str, Any]) -> None:
        if not self._clients:
            return
        message = json.dumps(data)
        if websockets is not None and hasattr(websockets, "broadcast"):
            try:
                websockets.broadcast(self._clients, message)
                return
            except Exception:
                pass
        dead: List[WebSocketServerProtocol] = []
        for client in list(self._clients):
            try:
                await client.send(message)
            except Exception:
                dead.append(client)
        for client in dead:
            self._clients.discard(client)

    def stop(self, timeout: float = 2.0) -> None:
        if not self._loop:
            self._started = False
            return

        async def _shutdown() -> None:
            if self._server is not None:
                self._server.close()
                await self._server.wait_closed()

        try:
            fut = asyncio.run_coroutine_threadsafe(_shutdown(), self._loop)
            fut.result(timeout=timeout)
        except Exception:
            pass

        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)

        if self._thread is not None:
            self._thread.join(timeout=timeout)

        self._started = False
        self._loop = None
        self._server = None
        self._ready.clear()
