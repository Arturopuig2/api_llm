# main.py
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Optional, Dict, List
import sqlite3
from pathlib import Path
import hashlib
import re

from llm import run_llm  # función que llama al modelo LLM

# --- CONFIGURACIÓN APP --- #
app = FastAPI(
    title="AULA RAG API – Asistente de contenidos para Primaria",
    version="0.1.0",
    description="API para hacer preguntas de Primaria (Matemáticas, Lengua, Valencià, Inglés)."
)

DB_PATH = Path("aula_rag.db")
templates = Jinja2Templates(directory="templates")


# --- BBDD --- #
def init_db():
    """
    Crea la base de datos y las tablas 'users', 'interactions' y 'docs' si no existen.
    """
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Tabla de usuarios
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            grade TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    # Tabla de interacciones (preguntas/respuestas)
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS interactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject TEXT NOT NULL,   -- asignatura (mates, lengua, valencia, ingles)
            user_id INTEGER,
            grade TEXT,
            topic TEXT,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    # 🔹 Tabla de documentos para el RAG
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS docs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject TEXT,            -- opcional, por si quieres marcar mates/lengua...
            grade TEXT,              -- opcional, curso
            title TEXT,
            chunk_index INTEGER,
            text TEXT NOT NULL,
            embedding BLOB NOT NULL
        )
        """
    )

    conn.commit()
    conn.close()

init_db()


# --- UTILIDADES USUARIOS --- #
def hash_password(password: str) -> str:
    """
    Devuelve un hash de la contraseña.
    (Para un proyecto real usaríamos bcrypt/argon2; aquí sha256 basta para la práctica.)
    """
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def create_user(email: str, password: str, grade: Optional[str], username: Optional[str] = None) -> int:
    """
    Crea un usuario nuevo con email + password (hash) + opcional username.
    Lanza ValueError si el email ya existe.
    """
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # ¿Ya existe este email?
    cur.execute("SELECT id FROM users WHERE email = ?", (email,))
    row = cur.fetchone()
    if row:
        conn.close()
        raise ValueError("El email ya está registrado")

    if not username or not username.strip():
        username = email  # si no dan nombre, usamos el propio email

    password_hash = hash_password(password)

    cur.execute(
        "INSERT INTO users (username, email, password_hash, grade) VALUES (?, ?, ?, ?)",
        (username, email, password_hash, grade),
    )
    user_id = cur.lastrowid
    conn.commit()
    conn.close()
    return user_id


def verify_user(email: str, password: str) -> Optional[tuple[int, str]]:
    """
    Comprueba email + contraseña.
    Devuelve (user_id, username) si es correcto, o None si no.
    """
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute(
        "SELECT id, username, password_hash FROM users WHERE email = ?",
        (email,),
    )
    row = cur.fetchone()
    conn.close()

    if not row:
        return None

    user_id, username, stored_hash = row
    if stored_hash == hash_password(password):
        return user_id, username
    return None


# --- MODELOS Pydantic --- #
class RegisterRequest(BaseModel):
    email: str
    password: str
    username: Optional[str] = None
    grade: Optional[str] = None


class LoginRequest(BaseModel):
    email: str
    password: str


class LoginResponse(BaseModel):
    user_id: int
    email: str
    username: Optional[str] = None


class AskRequest(BaseModel):
    subject: str                # Asignatura (obligatoria)
    user_id: int                # ID de usuario (viene del login)
    grade: Optional[str] = None
    question: str               # Pregunta del alumno
    # 👇 Ya NO pedimos topic_hint al cliente


class AskResponse(BaseModel):
    interaction_id: int
    answer: str
    labels: Dict[str, str]


# --- ENDPOINTS GET --- #
@app.get("/")
def read_root():
    """
    Landing mínima: explica qué es esta API y qué endpoints hay.
    """
    return {
        "mensaje": "Bienvenido a AULA TUTORA – Asistente de contenidos para Primaria",
        "endpoints": {
            "GET /": "Esta landing.",
            "GET /chat": "Frontend HTML para que el alumno haga preguntas.",
            "POST /api/register": "Registro de usuario (email + password de 8 dígitos).",
            "POST /api/login": "Login (email + password de 8 dígitos).",
            "POST /api/ask": "Envía una pregunta y devuelve la respuesta del LLM.",
            "GET /api/history": "Historial de preguntas/respuestas.",
            "/docs": "Documentación interactiva Swagger generada automáticamente."
        }
    }


@app.get("/api/hola/")
def hola(user: str):
    """
    Hola desde GET (endpoint de prueba).
    """
    if user == "Arturo":
        return {"mensaje": f"Bienvenido {user}."}
    else:
        return {"mensaje": "Adiós."}


@app.get("/chat", response_class=HTMLResponse)
def chat_page(request: Request):
    """
    Página de chat: frontend sencillo que llama a /api/register, /api/login y /api/ask.
    """
    return templates.TemplateResponse(
        "chat.html",
        {"request": request}
    )


@app.get("/api/history")
def get_history(limit: int = 20, subject: Optional[str] = None):
    """
    Devuelve el historial de interacciones.
    - limit: máximo de registros (por defecto 20)
    - subject: opcional, filtra por asignatura (matematicas, lengua, valencia, ingles)
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    if subject:
        cur.execute(
            """
            SELECT id, subject, user_id, grade, topic, question, answer, created_at
            FROM interactions
            WHERE subject = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (subject, limit),
        )
    else:
        cur.execute(
            """
            SELECT id, subject, user_id, grade, topic, question, answer, created_at
            FROM interactions
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        )

    rows = cur.fetchall()
    conn.close()

    history: List[Dict[str, object]] = []
    for r in rows:
        history.append(
            {
                "id": r["id"],
                "subject": r["subject"],
                "user_id": r["user_id"],
                "grade": r["grade"],
                "topic": r["topic"],       # 🔹 aquí tienes el tema guardado
                "question": r["question"],
                "answer": r["answer"],
                "created_at": r["created_at"],
            }
        )

    return history


# --- ENDPOINTS POST: registro / login / ask --- #
@app.post("/api/register", response_model=LoginResponse)
def register_user(payload: RegisterRequest):
    """
    Crea un nuevo usuario con email + password (8 dígitos) + opcional username.
    Devuelve user_id + email + username.
    """
    # Validar formato básico de email
    if not re.match(r"[^@]+@[^@]+\.[^@]+", payload.email):
        return JSONResponse(
            status_code=400,
            content={"detail": "El email no tiene un formato válido."},
        )

    # Validar que la contraseña tiene exactamente 8 dígitos numéricos
    if not (len(payload.password) == 8 and payload.password.isdigit()):
        return JSONResponse(
            status_code=400,
            content={"detail": "La contraseña debe tener exactamente 8 dígitos numéricos."},
        )

    try:
        user_id = create_user(
            email=payload.email,
            password=payload.password,
            grade=payload.grade,
            username=payload.username,
        )
    except ValueError as e:
        return JSONResponse(
            status_code=400,
            content={"detail": str(e)},
        )

    return LoginResponse(
        user_id=user_id,
        email=payload.email,
        username=payload.username or payload.email,
    )


@app.post("/api/login", response_model=LoginResponse)
def login_user(payload: LoginRequest):
    """
    Comprueba email + password (8 dígitos).
    Devuelve user_id + email + username si son correctos.
    """
    result = verify_user(payload.email, payload.password)
    if result is None:
        return JSONResponse(
            status_code=401,
            content={"detail": "Email o contraseña incorrectos"},
        )

    user_id, username = result
    return LoginResponse(
        user_id=user_id,
        email=payload.email,
        username=username,
    )


@app.post("/api/ask", response_model=AskResponse)
def ask_rag(payload: AskRequest):
    """
    Endpoint principal:
    1) Llama al LLM (AULA TUTORA) para obtener respuesta y etiquetas.
    2) Guarda en la base de datos.
    3) Devuelve respuesta + labels + id.
    """

    # 1) Llamar al LLM
    llm_result = run_llm(
        subject=payload.subject,
        grade=payload.grade,
        topic_hint=None,           # 🔹 ya no viene del usuario
        question=payload.question,
    )

    answer = llm_result.get("answer", "")
    tema = llm_result.get("tema", "desconocido")          # 🔹 tema calculado por el LLM
    dificultad = llm_result.get("dificultad", "desconocida")

    labels = {
        "asignatura": payload.subject,
        "tema": tema,             # aunque el front no lo use, lo devolvemos
        "dificultad": dificultad,
    }

    # 2) Guardar en la base de datos (incluyendo topic)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO interactions (subject, user_id, grade, topic, question, answer)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            payload.subject,
            payload.user_id,
            payload.grade,
            tema,                  # 🔹 guardamos el tema aquí
            payload.question,
            answer,
        ),
    )
    interaction_id = cur.lastrowid
    conn.commit()
    conn.close()

    # 3) Responder
    return AskResponse(
        interaction_id=interaction_id,
        answer=answer,
        labels=labels,
    )