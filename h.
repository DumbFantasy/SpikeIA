import os
from io import BytesIO
from google import genai
from google.genai import types
from PIL import Image

NOMBRE_IA = "PixelLoop"
MAX_ITERACIONES = 3

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def generar_imagen(prompt: str) -> Image.Image:
    respuesta = client.models.generate_content(
        model="gemini-2.5-flash-image",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
        ),
    )
    for parte in respuesta.candidates[0].content.parts:
        if parte.inline_data:
            return Image.open(BytesIO(parte.inline_data.data))
    raise RuntimeError("No se recibió ninguna imagen.")


def editar_imagen(imagen: Image.Image, instruccion_edicion: str) -> Image.Image:
    respuesta = client.models.generate_content(
        model="gemini-2.5-flash-image",
        contents=[imagen, instruccion_edicion],
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
        ),
    )
    for parte in respuesta.candidates[0].content.parts:
        if parte.inline_data:
            return Image.open(BytesIO(parte.inline_data.data))
    raise RuntimeError("No se recibió la imagen editada.")


def evaluar_y_proponer_edicion(objetivo: str, imagen: Image.Image) -> str:
    respuesta = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            imagen,
            (
                f"Eres {NOMBRE_IA}. Objetivo visual: '{objetivo}'. "
                "Observa la imagen. Si ya cumple bien con el objetivo, responde exactamente: APROBADA. "
                "Si necesita mejoras, escribe una instrucción breve y clara para editarla."
            ),
        ],
    )
    return (respuesta.text or "").strip()


def ejecutar_bucle(objetivo: str):
    prompt_inicial = f"Ilustración limpia y detallada de: {objetivo}"
    imagen_actual = generar_imagen(prompt_inicial)
    imagen_actual.save("iteracion_0.png")

    for i in range(1, MAX_ITERACIONES + 1):
        decision = evaluar_y_proponer_edicion(objetivo, imagen_actual)
        print(f"[Iteración {i}] Evaluación: {decision}")
        if decision == "APROBADA":
            break
        imagen_actual = editar_imagen(imagen_actual, decision)
        imagen_actual.save(f"iteracion_{i}.png")

    imagen_actual.save("resultado_final.png")
    print("Proceso terminado. Guardado en resultado_final.png")


if __name__ == "__main__":
    ejecutar_bucle("un zorro leyendo un libro bajo una lámpara cálida en estilo acuarela")
