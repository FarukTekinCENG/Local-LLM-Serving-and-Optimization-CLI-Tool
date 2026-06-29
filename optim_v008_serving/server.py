"""
SlimServe FastAPI serving layer (v008)
======================================
OpenAI-compatible REST server supporting:
- /v1/chat/completions (streaming and non-streaming)
- /v1/models
- /v1/stats (custom engine instrumentation)

Integrates session-local KV compaction and layer skipping directly.
"""

from __future__ import annotations

import argparse
import sys
import os
import uuid
import time
import json
import logging
from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field

# Add parent path to import slimserve
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "optim_v006_model_source")))

try:
    from fastapi import FastAPI, HTTPException, Depends
    from fastapi.responses import StreamingResponse
    from slimserve import Engine, EngineConfig
    import uvicorn
except ImportError:
    print("[ERROR] Please install dependencies first using install.sh")
    sys.exit(1)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("slimserve.server")

app = FastAPI(
    title="SlimServe Model Serving Engine",
    description="High-performance, KV-compacted OpenAI-compatible REST server",
    version="0.8.0"
)

# Global engine instance
_engine: Optional[Engine] = None


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    max_tokens: int = Field(default=128, ge=1)
    stream: bool = False
    session_id: Optional[str] = None

class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str = "stop"

class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4()}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionResponseChoice]


# ---------------------------------------------------------------------------
# Dependency helper
# ---------------------------------------------------------------------------

def get_engine() -> Engine:
    if _engine is None:
        raise HTTPException(status_code=503, detail="Engine not loaded or ready.")
    return _engine


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/v1/models")
async def list_models(engine: Engine = Depends(get_engine)):
    return {
        "object": "list",
        "data": [
            {
                "id": engine.config.model_path,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "slimserve"
            }
        ]
    }

@app.get("/v1/stats")
async def get_stats(engine: Engine = Depends(get_engine)):
    """Exposes real-time engine statistics including KV ratio and active sessions."""
    return engine.memory_stats()

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest, engine: Engine = Depends(get_engine)):
    # Re-use or generate a session ID
    sess_id = request.session_id or str(uuid.uuid4())

    if request.stream:
        # Yield Server-Sent Events (SSE) for OpenAI streaming compliance
        def stream_generator():
            try:
                prompt = engine._format_chat_messages(
                    [{"role": m.role, "content": m.content} for m in request.messages]
                )
                chunk_id = f"chatcmpl-{uuid.uuid4()}"
                created_time = int(time.time())

                for token in engine.generate_stream(
                    prompt=prompt,
                    max_new_tokens=request.max_tokens,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    session_id=sess_id
                ):
                    chunk = {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": created_time,
                        "model": request.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": token},
                                "finish_reason": None
                            }
                        ]
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"

                # Final finish token chunk
                final_chunk = {
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "created": created_time,
                    "model": request.model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": "stop"
                        }
                    ]
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as e:
                logger.error(f"Error in streaming completion: {e}", exc_info=True)
                yield f"data: {json.dumps({'error': str(e)})}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(stream_generator(), media_type="text/event-stream")

    else:
        # Non-streaming implementation
        try:
            res = engine.chat(
                messages=[{"role": m.role, "content": m.content} for m in request.messages],
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                session_id=sess_id
            )
            return ChatCompletionResponse(
                model=request.model,
                choices=[
                    ChatCompletionResponseChoice(
                        index=0,
                        message=ChatMessage(role="assistant", content=res.text)
                    )
                ]
            )
        except Exception as e:
            logger.error(f"Error in chat completions: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))


def start_server():
    parser = argparse.ArgumentParser(description="SlimServe REST Server API")
    parser.add_argument("--model", type=str, required=True, help="Model name, path or GGUF")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Binding host")
    parser.add_argument("--port", type=int, default=8000, help="Binding port")
    parser.add_argument("--context-window", type=int, default=4096, help="Max context window")
    parser.add_argument("--no-compaction", action="store_true", help="Disable KV compaction")
    parser.add_argument("--no-skip", action="store_true", help="Disable layer skipping")
    args = parser.parse_args()

    # Configure engine settings
    config = EngineConfig(
        model_path=args.model,
        context_window=args.context_window,
        kv_compaction_enabled=not args.no_compaction,
        layer_skip_enabled=not args.no_skip
    )

    global _engine
    logger.info("Initializing SlimServe Engine...")
    _engine = Engine(args.model, config=config)
    _engine.load()
    logger.info("Engine loaded and ready.")

    # Launch Uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    start_server()
