"""Web interface for Aegis: HTTP API + WebSocket + web chat UI.

All interfaces share the same AgentLoop instance and conversation/memory.
The FastAPI app runs in a background thread so the terminal chat can run
concurrently in the foreground.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from typing import Any

from brain.agent_loop import AgentLoop
from core.config import Config
from core.logging_setup import get_logger
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn

logger = get_logger()


class ChatRequest(BaseModel):
    message: str
    source: str = "web"


class ChatResponse(BaseModel):
    response: str
    status: str = "ok"


# HTML chat UI served at /chat
CHAT_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Aegis — Local AI Agent</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #0f172a; color: #e2e8f0; height: 100vh; display: flex; flex-direction: column; }
        header { background: #1e293b; padding: 1rem; border-bottom: 1px solid #334155; display: flex; align-items: center; gap: 0.75rem; }
        .status-dot { width: 8px; height: 8px; background: #22c55e; border-radius: 50%; animation: pulse 2s infinite; }
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.5; } }
        h1 { font-size: 1rem; color: #38bdf8; }
        main { flex: 1; padding: 1.5rem; overflow-y: auto; display: flex; flex-direction: column; gap: 1rem; }
        .message { max-width: 80%; padding: 0.75rem 1rem; border-radius: 0.75rem; line-height: 1.4; }
        .user { align-self: flex-end; background: #3b82f6; color: #ffffff; border-bottom-right-radius: 0.25rem; }
        .agent { align-self: flex-start; background: #334155; color: #e2e8f0; border-bottom-left-radius: 0.25rem; }
        .agent.thinking { opacity: 0.7; font-style: italic; }
        .meta { font-size: 0.7rem; color: #94a3b8; margin-top: 0.25rem; }
        .input-area { padding: 1rem; background: #1e293b; border-top: 1px solid #334155; }
        #input { width: 100%; padding: 0.75rem 1rem; background: #0f172a; border: 1px solid #475569; border-radius: 0.5rem; color: #e2e8f0; font-size: 1rem; }
        #input:focus { outline: none; border-color: #38bdf8; }
        button { padding: 0.75rem 1.5rem; background: #38bdf8; color: #0f172a; border: none; border-radius: 0.5rem; font-weight: 600; cursor: pointer; margin-top: 0.5rem; }
        button:hover { background: #7dd3fc; }
        button:disabled { background: #64748b; cursor: not-allowed; }
        #status { margin-left: auto; font-size: 0.75rem; color: #94a3b8; }
    </style>
</head>
<body>
    <header>
        <div class="status-dot"></div>
        <h1>Aegis Agent</h1>
        <div id="status">Connected</div>
    </header>
    <main id="chat"></main>
    <div class="input-area">
        <input type="text" id="input" placeholder="Type your message..." autocomplete="off">
        <button id="send">Send</button>
    </div>
    <script>
        const ws = new WebSocket(`ws://${window.location.host}/ws`);
        const chat = document.getElementById('chat');
        const input = document.getElementById('input');
        const sendBtn = document.getElementById('send');
        const statusDiv = document.getElementById('status');

        ws.onopen = () => { statusDiv.textContent = 'Connected'; statusDiv.style.color = '#22c55e'; };
        ws.onclose = () => { statusDiv.textContent = 'Disconnected'; statusDiv.style.color = '#ef4444'; sendBtn.disabled = true; input.disabled = true; };
        ws.onerror = () => { statusDiv.textContent = 'Error'; statusDiv.style.color = '#ef4444'; };

        function addMessage(text, role) {
            const div = document.createElement('div');
            div.className = 'message ' + role;
            div.textContent = text;
            const meta = document.createElement('div');
            meta.className = 'meta';
            meta.textContent = new Date().toLocaleTimeString();
            div.appendChild(meta);
            chat.appendChild(div);
            chat.scrollTop = chat.scrollHeight;
        }

        async function sendMessage() {
            const text = input.value.trim();
            if (!text) return;
            addMessage(text, 'user');
            input.value = '';
            sendBtn.disabled = true;
            input.disabled = true;

            const thinking = document.createElement('div');
            thinking.className = 'message agent thinking';
            thinking.textContent = 'Aegis is thinking...';
            chat.appendChild(thinking);
            chat.scrollTop = chat.scrollHeight;

            try {
                const resp = await fetch('/api/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ message: text, source: 'web' })
                });
                const data = await resp.json();
                thinking.remove();
                addMessage(data.response, 'agent');
            } catch (err) {
                thinking.remove();
                addMessage('Error: ' + err.message, 'agent');
            } finally {
                sendBtn.disabled = false;
                input.disabled = false;
                input.focus();
            }
        }

        sendBtn.onclick = sendMessage;
        input.onkeypress = (e) => { if (e.key === 'Enter') sendMessage(); };
        input.focus();
    </script>
</body>
</html>"""


class WebInterface:
    """Wraps the FastAPI app and uvicorn server for the Aegis agent."""

    def __init__(self, agent: AgentLoop, cfg: Config) -> None:
        self.agent = agent
        self.cfg = cfg
        self.app = FastAPI(title="Aegis Agent API")
        self._server_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._setup_routes()

    def _setup_routes(self) -> None:
        app = self.app

        @app.get("/api/status")
        def api_status() -> dict[str, Any]:
            return self.agent.status()

        @app.post("/api/chat", response_model=ChatResponse)
        def api_chat(req: ChatRequest) -> ChatResponse:
            """Handle a chat message via HTTP."""
            try:
                response = self.agent.run_turn(req.message, source=req.source)
                return ChatResponse(response=response, status="ok")
            except Exception as exc:  # noqa: BLE001
                logger.error("Chat API error: %s", exc)
                return ChatResponse(response=f"Error: {exc}", status="error")

        @app.websocket("/ws")
        async def ws_chat(websocket: WebSocket) -> None:
            """WebSocket endpoint for real-time chat."""
            await websocket.accept()
            try:
                while True:
                    data = await websocket.receive_text()
                    try:
                        msg = json.loads(data)
                        message = msg.get("message", "")
                        source = msg.get("source", "web")
                    except json.JSONDecodeError:
                        message = data
                        source = "web"

                    if not message:
                        continue

                    loop = asyncio.get_event_loop()
                    response = await loop.run_in_executor(
                        None, self.agent.run_turn, message, source
                    )

                    await websocket.send_text(json.dumps({
                        "response": response,
                        "status": "ok",
                    }))
            except WebSocketDisconnect:
                pass
            except Exception as exc:  # noqa: BLE001
                logger.error("WebSocket error: %s", exc)
                try:
                    await websocket.send_text(json.dumps({
                        "response": f"Error: {exc}",
                        "status": "error",
                    }))
                except Exception:
                    pass

        @app.get("/chat", response_class=HTMLResponse)
        def chat_ui() -> str:
            return CHAT_HTML

    def start(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        """Start the uvicorn server in a background thread."""
        if self._server_thread is not None and self._server_thread.is_alive():
            logger.warning("Web server already running")
            return

        config = uvicorn.Config(
            app=self.app,
            host=host,
            port=port,
            log_level="warning",
            access_log=False,
        )
        server = uvicorn.Server(config)

        def run() -> None:
            asyncio.run(server.serve())

        self._server_thread = threading.Thread(target=run, daemon=True)
        self._server_thread.start()
        logger.info("Web server started on http://%s:%s", host, port)
        print(f"[web] HTTP API: http://{host}:{port}/api")
        print(f"[web] Chat UI:  http://{host}:{port}/chat")
        print(f"[web] WebSocket: ws://{host}:{port}/ws")

    def stop(self) -> None:
        """Signal the server to stop."""
        self._stop_event.set()
        if self._server_thread is not None:
            self._server_thread.join(timeout=5.0)