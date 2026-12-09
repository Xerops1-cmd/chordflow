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
from fastapi.responses import FileResponse
from openai import OpenAI, AuthenticationError, PermissionDeniedError, RateLimitError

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

@app.get("/api/open-audio/search")
def search_open_audio(title: str, artist: str = ""):
    title = title.strip()[:140]
    artist = artist.strip()[:140]
    if len(title) < 2:
        raise HTTPException(400, "Введи название песни.")
    safe_title = title.replace('"', " ").replace(":", " ").strip()
    safe_artist = artist.replace('"', " ").replace(":", " ").strip()
    query = f'mediatype:audio AND title:"{safe_title}"'
    if safe_artist:
        query += f' AND creator:"{safe_artist}"'
    def search_docs(q):
        params = urllib.parse.urlencode({
            "q": q, "fl[]": ["identifier", "title", "creator"],
            "rows": "18", "page": "1", "output": "json",
        }, doseq=True)
        return _ia_json(IA_SEARCH_URL + "?" + params).get("response", {}).get("docs", [])
    try:
        docs = search_docs(query)
        if not docs and safe_artist:
            docs = search_docs(f'mediatype:audio AND title:"{safe_title}"')
        results = []
        for doc in docs[:18]:
            identifier = str(doc.get("identifier", ""))
            if not identifier:
                continue
            try:
                record = _ia_metadata(identifier)
                meta = record.get("metadata", {})
                if not _allowed_ia_license(meta):
                    continue
                filename = _select_ia_audio_file(record.get("files", []))
                if not filename:
                    continue
                results.append({
                    "identifier": identifier,
                    "title": str(meta.get("title") or doc.get("title") or identifier)[:180],
                    "artist": str(meta.get("creator") or doc.get("creator") or "Исполнитель не указан")[:180],
                    "license": str(meta.get("licenseurl", "")),
                    "license_notice": "Лицензия указана загрузившим пользователем Internet Archive; проверь карточку записи.",
                    "filename": filename,
                    "audio_url": "https://archive.org/download/" + urllib.parse.quote(identifier, safe="") + "/" + urllib.parse.quote(filename, safe=""),
                    "page_url": "https://archive.org/details/" + urllib.parse.quote(identifier, safe=""),
                })
            except Exception as exc:
                print("IA_ITEM_SKIPPED", identifier, type(exc).__name__)
        return {"results": results, "source": "Internet Archive", "count": len(results)}
    except HTTPException:
        raise
    except Exception as exc:
        print("IA_SEARCH_FAILED", type(exc).__name__)
        raise HTTPException(502, "Не удалось выполнить поиск открытого аудио. Попробуй позже.") from exc

def _estimate_chords(wav_path: str):
    with wave.open(wav_path, "rb") as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if sample_rate <= 0 or samples.size < sample_rate * 3:
        raise HTTPException(422, "В аудиофрагменте слишком мало звука.")
    samples = samples / 32768.0
    fft_size = 8192
    hop = int(sample_rate * 0.75)
    window = np.hanning(fft_size).astype(np.float32)
    freqs = np.fft.rfftfreq(fft_size, 1.0 / sample_rate)
    valid = (freqs >= 65) & (freqs <= 1500)
    midi = np.rint(69 + 12 * np.log2(np.maximum(freqs[valid], 1e-6) / 440.0)).astype(int)
    pitch_classes = midi % 12
    note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    templates, labels = [], []
    for root in range(12):
        for suffix, intervals in (("", (0, 4, 7)), ("m", (0, 3, 7))):
            template = np.zeros(12, dtype=np.float32)
            for interval, weight in zip(intervals, (1.0, 0.85, 0.7)):
                template[(root + interval) % 12] = weight
            templates.append(template / np.linalg.norm(template))
            labels.append(note_names[root] + suffix)
    templates = np.asarray(templates)
    segments, last_chord, segment_start, segment_conf = [], None, 0.0, []
    max_samples = min(samples.size, sample_rate * 240)
    for start in range(0, max(1, max_samples - fft_size), hop):
        frame = samples[start:start + fft_size]
        if frame.size != fft_size or np.sqrt(np.mean(frame * frame)) < 0.006:
            continue
        spectrum = np.abs(np.fft.rfft(frame * window))[valid]
        chroma = np.zeros(12, dtype=np.float32)
        np.add.at(chroma, pitch_classes, spectrum)
        chroma = np.sqrt(chroma)
        norm = np.linalg.norm(chroma)
        if norm <= 1e-8:
            continue
        scores = templates @ (chroma / norm)
        best = int(np.argmax(scores))
        chord, confidence = labels[best], float(scores[best])
        timestamp = start / sample_rate
        if last_chord is None:
            last_chord, segment_start, segment_conf = chord, timestamp, [confidence]
        elif chord == last_chord:
            segment_conf.append(confidence)
        else:
            if timestamp - segment_start >= 0.75:
                segments.append({"start": round(segment_start, 2), "end": round(timestamp, 2), "chord": last_chord, "confidence": round(float(np.mean(segment_conf)), 2)})
            last_chord, segment_start, segment_conf = chord, timestamp, [confidence]
    if last_chord and max_samples / sample_rate - segment_start >= 0.75:
        segments.append({"start": round(segment_start, 2), "end": round(max_samples / sample_rate, 2), "chord": last_chord, "confidence": round(float(np.mean(segment_conf)), 2)})
    merged = []
    for segment in segments:
        if merged and merged[-1]["chord"] == segment["chord"]:
            merged[-1]["end"] = segment["end"]
            merged[-1]["confidence"] = round((merged[-1]["confidence"] + segment["confidence"]) / 2, 2)
        else:
            merged.append(segment)
    return merged[:100], round(max_samples / sample_rate, 1)


@app.post("/api/analyze-chords-upload")
async def analyze_chords_upload(request: Request):
    """Analyze an audio file explicitly uploaded by the user; no external audio source is fetched."""
    try:
        form = await request.form()
    except Exception as exc:
        raise HTTPException(400, "Не удалось прочитать загруженный аудиофайл.") from exc
    file = form.get("file")
    if not isinstance(file, UploadFile):
        raise HTTPException(400, "Выбери MP3, WAV, M4A, OGG или FLAC.")
    filename = (file.filename or "audio.mp3").lower()
    ext = Path(filename).suffix
    if ext not in IA_AUDIO_EXTENSIONS:
        raise HTTPException(415, "Поддерживаются MP3, WAV, M4A, OGG и FLAC.")
    data = await file.read(IA_MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "Файл пустой.")
    if len(data) > IA_MAX_BYTES:
        raise HTTPException(413, "Файл больше 25 МБ. Выбери более короткую или сжатую запись.")
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = os.path.join(temp_dir, "upload" + ext)
            wav_path = os.path.join(temp_dir, "analysis.wav")
            with open(source_path, "wb") as source_file:
                source_file.write(data)
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            completed = subprocess.run(
                [ffmpeg, "-nostdin", "-y", "-i", source_path, "-t", "240", "-vn", "-ac", "1", "-ar", "22050", "-f", "wav", wav_path],
                capture_output=True, text=True, timeout=120,
            )
            if completed.returncode != 0 or not os.path.exists(wav_path):
                raise HTTPException(422, "Не удалось прочитать аудио. Проверь формат файла.")
            chords, analyzed_seconds = _estimate_chords(wav_path)
        if not chords:
            raise HTTPException(422, "Не удалось выделить устойчивые аккорды. Попробуй другую запись.")
        return {
            "filename": Path(filename).name,
            "analyzed_seconds": analyzed_seconds,
            "chords": chords,
            "note": "Это предварительная спектральная оценка аккордов, а не точная профессиональная транскрипция. Анализируются первые 4 минуты; результат может ошибаться на плотной аранжировке, вокале и ударных."
        }
    except HTTPException:
        raise
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "Анализ занял слишком много времени. Попробуй более короткий файл.") from exc
    except Exception as exc:
        print("UPLOADED_AUDIO_CHORD_ANALYSIS_FAILED", type(exc).__name__)
        raise HTTPException(502, "Не удалось обработать загруженное аудио.") from exc

@app.post("/api/open-audio/analyze")
async def analyze_open_audio(request: Request):
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(400, "Некорректный запрос анализа.") from exc
    identifier, filename = str(body.get("identifier", "")), str(body.get("filename", ""))
    try:
        record = _ia_metadata(identifier)
        meta = record.get("metadata", {})
        if not _allowed_ia_license(meta):
            raise HTTPException(403, "У записи нет поддерживаемой открытой лицензии.")
        file_record = next((f for f in record.get("files", []) if f.get("name") == filename), None)
        if not file_record or not filename.lower().endswith(IA_AUDIO_EXTENSIONS):
            raise HTTPException(400, "Аудиофайл не найден в карточке записи.")
        try:
            size = int(file_record.get("size", 0))
        except (TypeError, ValueError):
            size = 0
        if size <= 0 or size > IA_MAX_BYTES:
            raise HTTPException(413, "Размер аудиозаписи превышает лимит 25 МБ.")
        audio_url = "https://archive.org/download/" + urllib.parse.quote(identifier, safe="") + "/" + urllib.parse.quote(filename, safe="")
        request_obj = urllib.request.Request(audio_url, headers={"User-Agent": "ChordFlow/1.0"})
        with urllib.request.urlopen(request_obj, timeout=35) as response:
            audio_data = response.read(IA_MAX_BYTES + 1)
        if len(audio_data) > IA_MAX_BYTES:
            raise HTTPException(413, "Аудиозапись превышает лимит 25 МБ.")
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = os.path.join(temp_dir, "source" + Path(filename).suffix.lower())
            wav_path = os.path.join(temp_dir, "analysis.wav")
            with open(source_path, "wb") as source_file:
                source_file.write(audio_data)
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            completed = subprocess.run(
                [ffmpeg, "-nostdin", "-y", "-i", source_path, "-t", "90", "-vn", "-ac", "1", "-ar", "22050", "-f", "wav", wav_path],
                capture_output=True, text=True, timeout=90,
            )
            if completed.returncode != 0 or not os.path.exists(wav_path):
                raise HTTPException(422, "Не удалось декодировать аудиозапись.")
            chords, analyzed_seconds = _estimate_chords(wav_path)
        if not chords:
            raise HTTPException(422, "Не удалось уверенно выделить аккорды в этом фрагменте.")
        return {
            "title": str(meta.get("title") or identifier),
            "artist": str(meta.get("creator") or ""),
            "identifier": identifier,
            "page_url": "https://archive.org/details/" + urllib.parse.quote(identifier, safe=""),
            "audio_url": audio_url,
            "license": str(meta.get("licenseurl", "")),
            "analyzed_seconds": analyzed_seconds,
            "chords": chords,
            "note": "Предварительная оценка по спектру звука, не профессиональная транскрипция. Анализируются первые 4 минуты; аккорды нужно сверить на слух. Привязка к строкам текста пока не выполняется.",
        }
    except HTTPException:
        raise
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "Анализ аудио занял слишком много времени.") from exc
    except Exception as exc:
        print("IA_AUDIO_ANALYSIS_FAILED", type(exc).__name__)
        raise HTTPException(502, "Не удалось скачать или проанализировать аудиозапись.") from exc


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
