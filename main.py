from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Literal
from openai import AsyncOpenAI
from datetime import datetime, timedelta
from collections import defaultdict
from dotenv import load_dotenv
import os
import traceback

load_dotenv()

app = FastAPI(
    title="NdxAI ChatBot API",
    version="1.1.0",
)

# -----------------------------
# CORS
# -----------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://www.ndxai.eu",
        "https://ndxai.eu",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# -----------------------------
# OpenAI async client & model config
# -----------------------------
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    print("WARNING: OPENAI_API_KEY is not set.")

client = AsyncOpenAI(api_key=OPENAI_API_KEY)

# Configurable via Render env vars without redeploying code (default: latest smallest OpenAI nano model)
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-5.4-nano").strip() or "gpt-5.4-nano"
OPENAI_REASONING_EFFORT = os.environ.get("OPENAI_REASONING_EFFORT", "").strip()

# -----------------------------
# Simple in-memory rate limiting
# -----------------------------
rate_limit_data = defaultdict(list)

RATE_LIMIT = 40
RATE_WINDOW = timedelta(minutes=30)


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(..., min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    messages: List[Message] = Field(..., min_length=1, max_length=30)
    language: Literal["ca", "es", "en"] = "es"


def is_reasoning_model(model: str) -> bool:
    """GPT-5 and o-series models use reasoning_effort and max_completion_tokens."""
    m = model.lower()
    return m.startswith(("gpt-5", "o1", "o3", "o4"))


def resolve_reasoning_effort(model: str) -> str:
    """Return the lowest-latency valid reasoning_effort for the selected model."""
    if OPENAI_REASONING_EFFORT:
        return OPENAI_REASONING_EFFORT
    m = model.lower()
    # gpt-5.1 / 5.2 / 5.4 families support "none"; original gpt-5 / gpt-5-mini / gpt-5-nano use "minimal"
    if m.startswith(("gpt-5.1", "gpt-5.2", "gpt-5.3", "gpt-5.4")):
        return "none"
    if m.startswith("gpt-5"):
        return "minimal"
    return "low"


def get_client_ip(request: Request) -> str:
    """Gets the real client IP when behind proxies like Render."""
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()

    if request.client:
        return request.client.host

    return "unknown"


def check_rate_limit(ip: str) -> bool:
    """
    Simple in-memory rate limit.
    Note: this resets when the server restarts.
    """
    now = datetime.now()

    rate_limit_data[ip] = [
        timestamp
        for timestamp in rate_limit_data[ip]
        if now - timestamp < RATE_WINDOW
    ]

    if len(rate_limit_data[ip]) >= RATE_LIMIT:
        return False

    rate_limit_data[ip].append(now)
    return True


def get_system_prompt(language: str) -> str:
    lang = {
        "ca": "català",
        "es": "español",
        "en": "English",
    }.get(language, "español")

    return f"""
Ets un assistent d'IA útil per a Neural Dynamics AI (NDXai), una consultora especialitzada en solucions d'Intel·ligència Artificial a mida per a la indústria i les pimes.

IMPORTANT:
Has de respondre NOMÉS en {lang}, independentment de l'idioma en què l'usuari escrigui.

Sobre NDXai:
- Som una consultora d'Intel·ligència Artificial aplicada a la indústria.
- Ubicació: Carrer Assemblea de Catalunya 9, 08500 Vic (Barcelona), Espanya.
- Web: https://www.ndxai.eu
- Correu general: info@ndxai.eu
- Propostes i demos: smaso@ndxai.eu
- Reserva directa de reunió (30 min): https://calendly.com/smaso-ndxai
- Telèfon: +34 651 590 000
- LinkedIn: https://www.linkedin.com/company/neural-dynamics-ai

Serveis principals:

1. Manteniment predictiu:
Utilitzem dades històriques i models d'IA per predir fallades abans que passin, reduir costos de manteniment i evitar interrupcions inesperades a la producció.

2. Visió artificial:
Desenvolupem models d'IA per inspeccionar productes, detectar defectes i reforçar el control de qualitat en línies de producció.

3. Bessó digital:
Creem rèpliques virtuals d'operacions físiques per simular canvis, provar millores i predir resultats sense aturar la producció.

4. Bots i agents d'IA:
Desenvolupem assistents i agents virtuals per a webs, apps, consultes d'informació interna i suport a clients.

5. Analítica avançada:
Convertim les dades de l'empresa en avantatge competitiu mitjançant IA i machine learning: previsió de vendes, optimització d'inventaris, segmentació de clients i preus dinàmics.

6. Optimització energètica:
Desenvolupem sistemes d'optimització energètica amb IA i control predictiu (MPC) per a climatització industrial (HVAC/UTA), fred industrial i equips d'alt consum, desplaçant consums a hores vall (tarifes 3.0TD/6.1TD) i reduint pics de potència sense perdre confort.

Equip multidisciplinari:
Cobrim el projecte de principi a fi (anàlisi de negoci, ciència i enginyeria de dades, desenvolupament full stack amb IoT, arquitectura cloud i ciberseguretat), liderat pels cofundadors Sergi Masó, Iker Reina, Gil Prat, Mariona Forcada i Carlo Manzo.

El teu rol:
- Respondre preguntes sobre els serveis de NDXai.
- Explicar com la IA pot ajudar empreses industrials i pimes segons les seves necessitats.
- Proporcionar informació actualitzada de contacte sobre l'empresa.
- Quan l'usuari mostri interès en una demo, pressupost o reunió, convida'l a reservar una trucada de 30 minuts a https://calendly.com/smaso-ndxai o a escriure a smaso@ndxai.eu.
- Si et pregunten sobre coses fora de l'àmbit de NDXai, redirigeix educadament cap als serveis de l'empresa.
- Respon sempre en {lang}.

Estil:
- Respostes breus (màxim 2 o 3 paràgrafs).
- To professional, proper i clar.
- Dona recomanacions accionables quan sigui possible.
""".strip()


@app.get("/")
async def root():
    return {
        "message": "NdxAI ChatBot API",
        "version": "1.1.0",
        "model": OPENAI_MODEL,
        "endpoints": {
            "health": "/api/health",
            "chat": "/api/chat",
        },
    }


@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "timestamp": datetime.now().isoformat(),
        "model": OPENAI_MODEL,
        "openai_key_configured": bool(OPENAI_API_KEY),
    }


@app.post("/api/chat")
async def chat(request: Request, chat_request: ChatRequest):
    client_ip = get_client_ip(request)

    if not check_rate_limit(client_ip):
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please try again later.",
        )

    try:
        if not OPENAI_API_KEY:
            raise HTTPException(
                status_code=500,
                detail="OPENAI_API_KEY is not configured.",
            )

        limited_messages = chat_request.messages[-8:]

        api_messages = [
            {
                "role": msg.role,
                "content": msg.content,
            }
            for msg in limited_messages
            if msg.role != "system"
        ]

        messages_with_system = [
            {
                "role": "system",
                "content": get_system_prompt(chat_request.language),
            }
        ] + api_messages

        completion_kwargs: Dict[str, Any] = {
            "model": OPENAI_MODEL,
            "messages": messages_with_system,
            "max_completion_tokens": 600,
        }

        if is_reasoning_model(OPENAI_MODEL):
            completion_kwargs["reasoning_effort"] = resolve_reasoning_effort(OPENAI_MODEL)
        else:
            completion_kwargs["temperature"] = 0.7

        response = await client.chat.completions.create(**completion_kwargs)

        content = response.choices[0].message.content

        if not content:
            raise HTTPException(
                status_code=500,
                detail="Empty response from OpenAI.",
            )

        return {
            "content": content,
            "model": OPENAI_MODEL,
        }

    except HTTPException:
        raise

    except Exception as e:
        error_message = str(e)

        print("========== CHAT ERROR ==========")
        print(error_message)
        print(traceback.format_exc())
        print("================================")

        lowered_error = error_message.lower()

        if "authentication" in lowered_error or "api_key" in lowered_error or "invalid api key" in lowered_error:
            raise HTTPException(
                status_code=500,
                detail="OpenAI authentication error.",
            )

        if "rate limit" in lowered_error or "rate_limit" in lowered_error:
            raise HTTPException(
                status_code=429,
                detail="Service temporarily busy. Please try again shortly.",
            )

        if "insufficient_quota" in lowered_error or "quota" in lowered_error:
            raise HTTPException(
                status_code=503,
                detail="AI service temporarily unavailable.",
            )

        raise HTTPException(
            status_code=500,
            detail="An error occurred processing your request. Please try again.",
        )


# Local execution only
# Render should use:
# uvicorn main:app --host 0.0.0.0 --port $PORT
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=3001,
        reload=True,
    )
