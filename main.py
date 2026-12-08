"""
ChordFlow API — FastAPI starter.
Set OPENAI_API_KEY in the server environment. Never expose it to the browser.
"""
import os
from fastapi import FastAPI, HTTPException, Request
from starlette.datastructures import UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from openai import OpenAI

app = FastAPI(title="ChordFlow API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:8000").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

MAX_BYTES = 25 * 1024 * 1024
ALLOWED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm", ".mp4", ".mpeg", ".mpga"}

@app.get("/api/health")
def health():
    return {"ok": True, "service": "chordflow-api", "transcription_configured": bool(os.getenv("OPENAI_API_KEY"))}

@app.post("/api/analyze")
async def analyze(request: Request):
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(503, "На сервере не настроен OPENAI_API_KEY.")

    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" not in content_type.lower():
        raise HTTPException(400, "Сайт отправил аудио не в формате multipart/form-data.")

    try:
        raw_body = await request.body()
        print(
            "UPLOAD_DIAGNOSTIC",
            "content_type=", content_type,
            "content_length=", request.headers.get("content-length", "missing"),
            "body_bytes=", len(raw_body),
        )
        form = await request.form()
    except Exception as exc:
        print("UPLOAD_DIAGNOSTIC form_parse_error=", type(exc).__name__)
        raise HTTPException(400, "Не удалось прочитать форму загрузки аудио.") from exc

    file = form.get("file")
    if not isinstance(file, UploadFile):
        received_fields = ", ".join(str(key) for key in form.keys()) or "нет полей"
        raise HTTPException(400, f"Файл не получен. Поля формы: {received_fields}. Выбери аудиофайл заново.")

    filename = (file.filename or "audio.mp3").lower()
    ext = os.path.splitext(filename)[1]
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(415, "Неподдерживаемый формат аудио.")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Файл больше 25 МБ. Уменьши размер или раздели аудио.")
    if not data:
        raise HTTPException(400, "Пустой аудиофайл.")
    try:
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        # Current recommended file transcription model. The API key remains server-side.
        result = client.audio.transcriptions.create(
            model="gpt-transcribe",
            file=(filename, data, file.content_type or "application/octet-stream"),
        )
        return {
            "text": result.text,
            "model": "gpt-transcribe",
            "note": "Текст распознан. Для точной синхронизации строк и аккордов нужны временные метки/выравнивание и подтверждённая аккордовая разметка."
        }
    except Exception as exc:
        # Avoid returning provider internals or secrets to the client.
        raise HTTPException(502, "Не удалось выполнить распознавание аудио. Проверь настройки сервера и формат файла.") from exc

# Serve only the intended public assets from the repository root.
# Do not mount the whole project directory: that could expose Python source and config files.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@app.get("/", include_in_schema=False)
def serve_index():
    return FileResponse(os.path.join(BASE_DIR, "index.html"), media_type="text/html")

@app.get("/manifest.webmanifest", include_in_schema=False)
def serve_manifest():
    return FileResponse(
        os.path.join(BASE_DIR, "manifest.webmanifest"),
        media_type="application/manifest+json",
    )

@app.get("/sw.js", include_in_schema=False)
def serve_service_worker():
    return FileResponse(
        os.path.join(BASE_DIR, "sw.js"),
        media_type="application/javascript",
        headers={"Service-Worker-Allowed": "/"},
    )
