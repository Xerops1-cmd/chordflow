"""
ChordFlow API — FastAPI starter.
Set OPENAI_API_KEY in the server environment. Never expose it to the browser.
"""
import os
import re
import json
import math
import urllib.parse
import urllib.request
import wave
import numpy as np
import subprocess
import tempfile
from pathlib import Path
import imageio_ffmpeg
from fastapi import FastAPI, HTTPException, Request
from starlette.datastructures import UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from openai import OpenAI, AuthenticationError, PermissionDeniedError, RateLimitError
from docx import Document
from pypdf import PdfReader

app = FastAPI(title="ChordFlow API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:8000").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_VIDEO_BYTES = 100 * 1024 * 1024
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".mpeg", ".mpga"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".3gp"}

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
    ext = Path(filename).suffix
    is_video = ext in VIDEO_EXTENSIONS
    if ext not in AUDIO_EXTENSIONS and not is_video:
        raise HTTPException(
            415,
            "Формат не поддерживается. Загрузи MP3/WAV/M4A/OGG или видео MP4/MOV/MKV/AVI/WEBM."
        )

    upload_limit = MAX_VIDEO_BYTES if is_video else MAX_AUDIO_BYTES
    data = await file.read(upload_limit + 1)
    if len(data) > upload_limit:
        limit_mb = upload_limit // (1024 * 1024)
        raise HTTPException(413, f"Файл больше {limit_mb} МБ.")
    if not data:
        raise HTTPException(400, "Пустой файл.")

    upload_name = filename
    upload_mime = file.content_type or "application/octet-stream"

    if is_video:
        # Extract only the audio track; the video itself is never sent to the transcription API.
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                source_path = os.path.join(temp_dir, "source" + ext)
                audio_path = os.path.join(temp_dir, "extracted.mp3")
                with open(source_path, "wb") as source_file:
                    source_file.write(data)
                ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
                completed = subprocess.run(
                    [
                        ffmpeg, "-nostdin", "-y", "-i", source_path,
                        "-vn", "-t", "900", "-ac", "1", "-ar", "16000",
                        "-b:a", "64k", "-f", "mp3", audio_path,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=150,
                )
                if completed.returncode != 0 or not os.path.exists(audio_path):
                    print("VIDEO_AUDIO_EXTRACTION_FAILED", completed.stderr[-1200:])
                    raise HTTPException(
                        422,
                        "Не удалось извлечь звук из видео. Попробуй MP4 или MOV с аудиодорожкой."
                    )
                with open(audio_path, "rb") as audio_file:
                    data = audio_file.read(MAX_AUDIO_BYTES + 1)
                if not data:
                    raise HTTPException(422, "В видео не найдена звуковая дорожка.")
                if len(data) > MAX_AUDIO_BYTES:
                    raise HTTPException(413, "Извлечённая аудиодорожка слишком большая.")
            upload_name = "extracted-audio.mp3"
            upload_mime = "audio/mpeg"
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(422, "Видео слишком долго обрабатывается. Попробуй более короткий файл.") from exc
        except HTTPException:
            raise
        except Exception as exc:
            print("VIDEO_AUDIO_EXTRACTION_ERROR", type(exc).__name__)
            raise HTTPException(422, "Не получилось обработать видеофайл.") from exc

    try:
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        result = client.audio.transcriptions.create(
            model="gpt-transcribe",
            file=(upload_name, data, upload_mime),
        )
        return {
            "text": result.text,
            "model": "gpt-transcribe",
            "source_type": "video" if is_video else "audio",
            "note": (
                "Звук из видео обработан, текст песни распознан. Проверь разбивку на строки. "
                "Аккорды пока нужно добавить или проверить отдельно: распознавание текста само по себе их не определяет."
                if is_video else
                "Текст распознан. Проверь разбивку на строки; аккорды нужно добавить или проверить отдельно."
            )
        }
    except HTTPException:
        raise
    except AuthenticationError as exc:
        print("TRANSCRIPTION_FAILED AuthenticationError: OpenAI rejected the configured API key")
        raise HTTPException(
            502,
            "OpenAI отклонил API-ключ. В Render в переменной OPENAI_API_KEY должен быть Secret Key из OpenAI (обычно начинается с sk-), а не Tracking ID (начинается с key_). Сам ключ никому не отправляй."
        ) from exc
    except PermissionDeniedError as exc:
        print("TRANSCRIPTION_FAILED PermissionDeniedError")
        raise HTTPException(502, "У API-ключа нет доступа к этому проекту или модели. Проверь проект и разрешения ключа OpenAI.") from exc
    except RateLimitError as exc:
        print("TRANSCRIPTION_FAILED RateLimitError")
        raise HTTPException(502, "OpenAI отклонил запрос из-за лимита или отсутствия доступного бюджета API. Проверь Usage и Billing проекта.") from exc
    except Exception as exc:
        print("TRANSCRIPTION_FAILED", type(exc).__name__)
        raise HTTPException(502, "Не удалось распознать речь или вокал. Проверь настройки сервера и повтори попытку.") from exc


# Openly licensed audio search and lightweight chord estimation.
IA_SEARCH_URL = "https://archive.org/advancedsearch.php"
IA_META_URL = "https://archive.org/metadata/"
IA_MAX_BYTES = 25 * 1024 * 1024
IA_ALLOWED_LICENSES = (
    "creativecommons.org/publicdomain/zero/",
    "creativecommons.org/licenses/by/4.0/",
)
IA_AUDIO_EXTENSIONS = (".mp3", ".ogg", ".wav", ".flac", ".m4a")

def _ia_json(url: str, timeout: int = 18):
    request = urllib.request.Request(url, headers={"User-Agent": "ChordFlow/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read(5 * 1024 * 1024).decode("utf-8"))

def _ia_metadata(identifier: str):
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", identifier or ""):
        raise HTTPException(400, "Некорректный идентификатор аудиозаписи.")
    return _ia_json(IA_META_URL + urllib.parse.quote(identifier, safe=""))

def _allowed_ia_license(metadata: dict) -> bool:
    license_url = str(metadata.get("licenseurl", "")).lower()
    return any(prefix in license_url for prefix in IA_ALLOWED_LICENSES)

def _select_ia_audio_file(files: list):
    candidates = []
    for item in files or []:
        name = str(item.get("name", ""))
        lower = name.lower()
        if not lower.endswith(IA_AUDIO_EXTENSIONS):
            continue
        try:
            size = int(item.get("size", 0))
        except (TypeError, ValueError):
            continue
        if size <= 0 or size > IA_MAX_BYTES:
            continue
        if item.get("source") in ("original", None):
            candidates.append((0 if lower.endswith(".mp3") else 1, size, name))
    if not candidates:
        return None
    candidates.sort(key=lambda row: (row[0], row[1]))
    return candidates[0][2]



MAX_DOCUMENT_BYTES = 15 * 1024 * 1024

@app.post("/api/import-document")
async def import_document(request: Request):
    """Extract editable text (including chord lines) from PDF or DOCX files."""
    try:
        form = await request.form()
    except Exception as exc:
        raise HTTPException(400, "Не удалось прочитать загруженный документ.") from exc

    file = form.get("file")
    if not isinstance(file, UploadFile):
        raise HTTPException(400, "Выбери PDF- или Word-файл.")

    filename = (file.filename or "").lower()
    ext = Path(filename).suffix
    if ext not in {".pdf", ".docx"}:
        raise HTTPException(415, "Поддерживаются только PDF и Word (.docx).")
    data = await file.read(MAX_DOCUMENT_BYTES + 1)
    if not data:
        raise HTTPException(400, "Файл пустой.")
    if len(data) > MAX_DOCUMENT_BYTES:
        raise HTTPException(413, "Документ больше 15 МБ.")

    try:
        import io
        if ext == ".docx":
            document = Document(io.BytesIO(data))
            chunks = []
            for paragraph in document.paragraphs:
                if paragraph.text.strip():
                    chunks.append(paragraph.text.rstrip())
            for table in document.tables:
                for row in table.rows:
                    cells = [cell.text.replace("\\n", " / ").strip() for cell in row.cells]
                    line = "    ".join(cell for cell in cells if cell)
                    if line:
                        chunks.append(line)
            extracted = "\\n".join(chunks).strip()
        else:
            reader = PdfReader(io.BytesIO(data), strict=False)
            pages = []
            for page in reader.pages:
                try:
                    page_text = page.extract_text(extraction_mode="layout") or ""
                except TypeError:
                    page_text = page.extract_text() or ""
                if page_text.strip():
                    pages.append(page_text.strip())
            extracted = "\\n\\n".join(pages).strip()
    except Exception as exc:
        print("DOCUMENT_IMPORT_FAILED", type(exc).__name__)
        raise HTTPException(422, "Не удалось прочитать документ. Проверь, что файл не повреждён и не защищён паролем.") from exc

    if not extracted:
        raise HTTPException(422, "В документе не найден текст. Если это скан или фотография страниц, понадобится OCR.")
    if len(extracted) > 200000:
        extracted = extracted[:200000]
    return {"text": extracted, "filename": file.filename, "characters": len(extracted),
            "note": "Текст извлечён. Проверь переносы строк и расположение аккордов перед загрузкой разметки."}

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
