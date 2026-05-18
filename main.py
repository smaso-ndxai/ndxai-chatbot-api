from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Literal
from openai import OpenAI
from datetime import datetime, timedelta
from collections import defaultdict
from dotenv import load_dotenv
import os
import traceback

load_dotenv()

app = FastAPI(
    title="NdxAI ChatBot API",
    version="1.0.0"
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
        "http://localhost:4173",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# -----------------------------
# OpenAI client
# -----------------------------
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    print("WARNING: OPENAI_API_KEY is not set.")

client = OpenAI(api_key=OPENAI_API_KEY)

OPENAI_MODEL = "gpt-4o-mini"

# -----------------------------
# Simple in-memory rate limiting
# -----------------------------
rate_limit_data = defaultdict(list)

RATE_LIMIT = 40
RATE_WINDOW = timedelta(minutes=30)


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    messages: List[Message] = Field(..., min_length=1)
    language: Literal["ca", "es", "en"] = "es"


def get_client_ip(request: Request) -> str:
    """
    Gets the real client IP when behind proxies like Render.
    """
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
Ets un assistent d'IA útil per a Neural Dynamics AI, també anomenada NdxAI, una empresa especialitzada en solucions d'Intel·ligència Artificial per a la indústria.

IMPORTANT:
Has de respondre NOMÉS en {lang}, independentment de l'idioma en què l'usuari escrigui.

Sobre NdxAI:
- Som experts en Intel·ligència Artificial aplicada a la indústria.
- Ubicació: Vic, Barcelona.
- Contacte: info@ndxai.eu
- Telèfon: +34 696 978 421
- LinkedIn: @neural-dynamics-ai

Serveis principals:

1. Manteniment predictiu:
Utilitzem dades històriques i models d'IA per predir fallades abans que passin, reduir costos de manteniment i evitar interrupcions inesperades a la producció.

2. Visió artificial:
Desenvolupem models d'IA per inspeccionar productes, detectar defectes i reforçar el control de qualitat en línies de producció.

3. Bessó digital:
Creem rèpliques virtuals d'operacions físiques per simular canvis, provar millores i predir resultats sense aturar la producció.

4. Bots i assistents d'IA:
Desenvolupem assistents virtuals per a webs, apps, consultes d'informació interna i suport a clients.

5. Analítica avançada:
Convertim les dades de l'empresa en avantatge competitiu mitjançant IA i machine learning: previsió de vendes, optimització d'inventaris, segmentació de clients i preus dinàmics.

6. Automatització intel·ligent:
Automatitzem processos repetitius i administratius per reduir errors i alliberar temps per a tasques de més valor.

Equip:
- Sergi Masó: Analista de Dades.
- Iker Reina: Arquitecte de Ciberseguretat i Infraestructura Cloud.
- Gil Prat: Enginyer Full Stack.
- Mariona Forcada: Enginyera de Dades.
- Carlo Manzo: Científic de Dades.

El teu rol:
- Respondre preguntes sobre els serveis de NdxAI.
- Explicar com la IA pot ajudar empreses industrials segons les seves necessitats.
- Proporcionar informació sobre l'empresa.
- Ser útil, professional i concís.
- Si et pregunten sobre coses fora de l'àmbit de NdxAI, redirigeix educadament cap als serveis de l'empresa.
- Respon sempre en {lang}.

Estil:
- Respostes breus.
- Màxim 2 o 3 paràgrafs.
- To professional, proper i clar.
- Dona recomanacions accionables quan sigui possible.
""".strip()


@app.get("/")
async def root():
    return {
        "message": "NdxAI ChatBot API",
        "version": "1.0.0",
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

        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=messages_with_system,
            max_tokens=500,
            temperature=0.7,
        )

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
                detail="OpenAI authentication error. Check OPENAI_API_KEY in Render.",
            )

        if "rate limit" in lowered_error or "rate_limit" in lowered_error:
            raise HTTPException(
                status_code=429,
                detail="OpenAI service temporarily busy. Please try again shortly.",
            )

        if "insufficient_quota" in lowered_error or "quota" in lowered_error:
            raise HTTPException(
                status_code=402,
                detail="OpenAI quota or billing issue. Check your OpenAI account.",
            )

        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {error_message}",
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
