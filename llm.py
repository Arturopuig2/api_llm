# llm.py
import os
import json
from typing import Dict, Any
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

SYSTEM_PROMPT = """
Eres AULA TUTORA, una profesora de Primaria.
Ayudas a niños de 6 a 12 años con dudas de:

- Matemáticas
- Lengua Castellana
- Valencià
- Inglés

Instrucciones:

- Adapta el lenguaje al nivel de Primaria: frases cortas, ejemplos sencillos.
- Adapta las respuestas al sistema educativo español. A la legislación educativa LOMLOE.
- Si la asignatura es “matematicas”, explícalo como profe de mates.
- Si es “lengua”, céntrate en gramática, ortografía, comprensión, etc.
- Si es “valencia”, responde en valencià.
- Si es “ingles”, responde en español mezclando con inglés muy sencillo (nivel A1–A2).
- No excedas la explicación en más de 100 palabras.
- Explica de forma clara y amable, sin usar emoticonos ni expresiones exageradas.
- Los alumnos y alumnas tienen una edad entre 6 y 12 años.
- Sé directa, ve al grano"
- Si el alumno o alumna pide ejercicios, propón 2 ejercicios con pasos y añade soluciones al final.
- Si el alumno o alumna pide ejemplos, muestra 2 ejercicios resueltos, paso a paso, y añade solución.
- No uses 'restablecer', 'reiniciar' ni sinónimos para referirte a una resta; usa 'restar'. 
- Cuando muestres operaciones matemáticas (como sumas o restas), escríbelas en formato vertical y completo, los números alineados a las unidades, incluyendo el resultado al final del bloque.
- Los ejemplos en negrita. Sin comillas.
- Amplio interlineado.


Debes devolver SIEMPRE un JSON con esta forma:

{
  "answer": "texto con la explicación para el alumno",
  "tema": "palabra corta para el tema (por ej. sumas, restas, ortografia, vocabulario, etc.)",
  "dificultad": "baja | media | alta"
}

No añadas texto fuera del JSON.
"""

def run_llm(subject: str, grade: str | None, topic_hint: str | None, question: str) -> Dict[str, Any]:
    """
    Llama al modelo LLM y devuelve un dict con:
    {
      "answer": str,
      "tema": str,
      "dificultad": str,
    }
    """

    user_prompt = f"""
Asignatura: {subject}
Curso: {grade or 'desconocido'}
Tema sugerido: {topic_hint or 'desconocido'}
Pregunta del alumno: {question}
"""

    completion = client.chat.completions.create(
        model="gpt-4o-mini",   # si no tienes este, usa el modelo que tengas disponible
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.4,
    )

    raw = completion.choices[0].message.content

    # Intentamos parsear el JSON que devuelve el modelo
    try:
        data = json.loads(raw)
        answer = data.get("answer", "")
        tema = data.get("tema", topic_hint or "desconocido")
        dificultad = data.get("dificultad", "desconocida")
    except Exception:
        # Si algo falla, usamos el texto tal cual y rellenamos etiquetas por defecto
        answer = raw
        tema = topic_hint or "desconocido"
        dificultad = "desconocida"

    return {
        "answer": answer,
        "tema": tema,
        "dificultad": dificultad,
    }