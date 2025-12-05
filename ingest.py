# ingest.py
import os, glob, sqlite3, pickle
from pathlib import Path

import numpy as np
from openai import OpenAI
from dotenv import load_dotenv
import PyPDF2


load_dotenv()
client = OpenAI()

DB_PATH = Path("aula_rag.db")

# Carpeta donde pondrás tus documentos de texto
DATA_DIR = Path("data/docs")
DATA_DIR.mkdir(parents=True, exist_ok=True)

EMBED_MODEL = "text-embedding-3-small"


def embed_texts(texts):
    """
    texts: lista de strings
    devuelve: lista de np.array(float32) con los embeddings
    """
    resp = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts
    )
    return [np.array(d.embedding, dtype="float32") for d in resp.data]


def split_into_chunks(text, max_chars=900):
    """
    Trocea el texto en bloques de ~900 caracteres, respetando saltos de línea.
    No hace falta que sea perfecto, solo que no sean trozos enormes.
    """
    paragraphs = text.split("\n")
    chunks = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(current) + len(para) + 1 <= max_chars:
            current += ("\n" if current else "") + para
        else:
            if current.strip():
                chunks.append(current.strip())
            current = para

    if current.strip():
        chunks.append(current.strip())

    return chunks


def main():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Vaciar tabla docs (para re-ingestar desde cero)
    cur.execute("DELETE FROM docs;")
    conn.commit()

    # Buscar recursivamente en data/docs y subcarpetas
    pattern = str(DATA_DIR / "**" / "*.*")
    files = glob.glob(pattern, recursive=True)
    print("Documentos encontrados en data/docs y subcarpetas:", files)

    for fp in files:
        ext = os.path.splitext(fp)[1].lower()

        # Leer texto según el tipo de archivo
        text = ""

        if ext in [".txt", ".md"]:
            # TXT / MD normales
            with open(fp, "r", encoding="utf-8") as f:
                text = f.read()

        elif ext == ".pdf":
            # PDF: intentamos extraer el texto
            print("Leyendo PDF:", fp)
            try:
                with open(fp, "rb") as f:
                    reader = PyPDF2.PdfReader(f)
                    pages_text = []
                    for page in reader.pages:
                        pages_text.append(page.extract_text() or "")
                    text = "\n".join(pages_text)
            except Exception as e:
                print("  Error leyendo PDF, se salta:", e)
                continue

        else:
            print("Saltando (no .txt/.md/.pdf):", fp)
            continue

        # Si no se ha conseguido texto útil, saltar
        if not text.strip():
            print("  (sin texto útil, se salta)")
            continue

        title = os.path.basename(fp)
        print(f"Ingestando {title}...")

        subject = None   # si quieres, luego podemos inferir mates/lengua por la carpeta
        grade = None

        chunks = split_into_chunks(text)
        if not chunks:
            print("  (sin chunks después de partir)")
            continue

        embeddings = embed_texts(chunks)

        for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            blob = pickle.dumps(emb)
            cur.execute(
                """
                INSERT INTO docs (subject, grade, title, chunk_index, text, embedding)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (subject, grade, title, idx, chunk, blob),
            )

    conn.commit()
    conn.close()
    print("Ingest terminado.")


if __name__ == "__main__":
    main()