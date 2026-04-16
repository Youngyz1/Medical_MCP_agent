import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai.types import Content, Part
import uuid

from dotenv import load_dotenv
load_dotenv()

os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY", "")

runner = None
session_service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global runner, session_service
    from agents.agent import build_agent
    agent = build_agent()
    session_service = InMemorySessionService()
    runner = Runner(
        agent=agent,
        app_name="MedicalAgent",
        session_service=session_service
    )
    yield

app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")

class QueryRequest(BaseModel):
    query: str

@app.get("/")
def chat_ui():
    return FileResponse("static/index.html")

@app.get("/chat")
def chat_ui2():
    return FileResponse("static/index.html")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
async def ask(req: QueryRequest):
    session_id = str(uuid.uuid4())
    user_id = "user"

    await session_service.create_session(
        app_name="MedicalAgent",
        user_id=user_id,
        session_id=session_id
    )

    message = Content(parts=[Part(text=req.query)], role="user")
    response_text = ""

    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=message
    ):
        if event.is_final_response():
            if event.content and event.content.parts:
                response_text = event.content.parts[0].text
                break

    return {"response": response_text}