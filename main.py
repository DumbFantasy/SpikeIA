import os
from io import BytesIO
from google import genai
from google.genai import types
from PIL import Image

NOMBRE_IA = "PixelLoop"
MAX_ITERACIONES = 3


def obtener_cliente() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "Falta la variable de entorno GEMINI_API_KEY. "
            "Configúrala antes de ejecutar el script."
        )
    return genai.Client(api_key=api_key)


def extraer_imagen(respuesta) -> Image.Image:
    candidatos = getattr(respuesta, "candidates", None) or []
    for candidato in candidatos:
        contenido = getattr(candidato, "content", None)
        partes = getattr(contenido, "parts", None) or []
        for parte in partes:
            datos = getattr(parte, "inline_data", None)
            if datos and getattr(datos, "data", None):
                return Image.open(BytesIO(datos.data))
    raise RuntimeError("La respuesta del modelo no incluyó ninguna imagen.")


def generar_imagen(cliente: genai.Client, prompt: str) -> Image.Image:
    respuesta = cliente.models.generate_content(
        model="gemini-2.5-flash-image",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
        ),
    )
    return extraer_imagen(respuesta)


def editar_imagen(
    cliente: genai.Client, imagen: Image.Image, instruccion_edicion: str
) -> Image.Image:
    respuesta = cliente.models.generate_content(
        model="gemini-2.5-flash-image",
        contents=[imagen, instruccion_edicion],
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
        ),
    )
    return extraer_imagen(respuesta)


def evaluar_y_proponer_edicion(
    cliente: genai.Client, objetivo: str, imagen: Image.Image
) -> str:
    respuesta = cliente.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            imagen,
            (
                f"Eres {NOMBRE_IA}. Objetivo visual: '{objetivo}'. "
                "Observa la imagen. Si ya cumple bien con el objetivo, "
                "responde exactamente: APROBADA. "
                "Si necesita mejoras, escribe una instrucción breve y clara "
                "para editarla."
            ),
        ],
    )
    return (respuesta.text or "").strip()


def ejecutar_bucle(objetivo: str) -> None:
    cliente = obtener_cliente()

    prompt_inicial = f"Ilustración limpia y detallada de: {objetivo}"
    imagen_actual = generar_imagen(cliente, prompt_inicial)
    imagen_actual.save("iteracion_0.png")

    for i in range(1, MAX_ITERACIONES + 1):
        decision = evaluar_y_proponer_edicion(cliente, objetivo, imagen_actual)
        print(f"[Iteración {i}] Evaluación: {decision}")
        if decision == "APROBADA":
            break
        imagen_actual = editar_imagen(cliente, imagen_actual, decision)
        imagen_actual.save(f"iteracion_{i}.png")

    imagen_actual.save("resultado_final.png")
    print("Listo. Imagen final guardada en resultado_final.png")


if __name__ == "__main__":
    ejecutar_bucle(
        "un zorro leyendo un libro bajo una lámpara cálida en estilo acuarela"
    )
