from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from wardenclyffe.llm.interface import WardenclyffeLLM
from wardenclyffe.llm.tools import WARDENCLYFFE_TOOLS
import os
import json
import asyncio

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

llm = WardenclyffeLLM()

viz_dir = os.path.join(os.path.dirname(__file__), "viz")
app.mount("/viz", StaticFiles(directory=viz_dir, html=True), name="viz")

@app.get("/api/tools")
def get_tools():
    return WARDENCLYFFE_TOOLS

@app.post("/api/tools/{tool_name}")
def execute_tool(tool_name: str, args: dict):
    return llm.execute_tool(tool_name, args)

@app.get("/api/state")
def get_state():
    return llm.execute_tool("get_state", {})

@app.websocket("/ws/simulate")
async def ws_simulate(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            cmd = json.loads(data)
            n = cmd.get("n_steps", 1)
            if llm.engine:
                for _ in range(n):
                    llm.engine.step()
                await websocket.send_json(llm.engine.get_state().to_dict())
            else:
                await websocket.send_json({"error": "No engine running"})
    except:
        pass
