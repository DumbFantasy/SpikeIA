import os
from io import BytesIO
import base64

from google import genai
from google.genai import types
from PIL import Image

NOMBRE_IA = "PixelLoop"
MAX_ITERACIONES = 3
MODELO_IMAGEN = "gemini-2.5-flash-image"
MODELO_TEXTO = "gemini-2.5-flash"


def obtener_cliente() -> genai.Client:
    clave = os.environ.get("GEMINI_API_KEY")

    if not clave:
        raise RuntimeError(
            "Falta GEMINI_API_KEY. "
            "Configura la variable antes de ejecutar el programa."
        )

    return genai.Client(api_key=clave)


cliente = obtener_cliente()


def extraer_imagen(respuesta) -> Image.Image:
    candidatos = getattr(respuesta, "candidates", None) or []

    for candidato in candidatos:
        contenido = getattr(candidato, "content", None)
        partes = getattr(contenido, "parts", None) or []

        for parte in partes:
            datos_en_linea = getattr(parte, "inline_data", None)
            datos = getattr(datos_en_linea, "data", None)

            if datos:
                if isinstance(datos, str):
                    datos = base64.b64decode(datos)

                return Image.open(BytesIO(datos)).convert("RGB")

    raise RuntimeError("El modelo no devolvió ninguna imagen.")


def generar_imagen(prompt: str) -> Image.Image:
    respuesta = cliente.models.generate_content(
        model=MODELO_IMAGEN,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["TEXT", "IMAGE"],
        ),
    )
    return extraer_imagen(respuesta)


def editar_imagen(
    imagen: Image.Image,
    instruccion_edicion: str,
) -> Image.Image:
    respuesta = cliente.models.generate_content(
        model=MODELO_IMAGEN,
        contents=[
            "Edita esta imagen siguiendo exactamente la instrucción:",
            instruccion_edicion,
            imagen,
        ],
        config=types.GenerateContentConfig(
            response_modalities=["TEXT", "IMAGE"],
        ),
    )
    return extraer_imagen(respuesta)


def evaluar_y_editar(
    objetivo: str,
    imagen: Image.Image,
) -> str:
    respuesta = cliente.models.generate_content(
        model=MODELO_TEXTO,
        contents=[
            imagen,
            (
                f"Eres {NOMBRE_IA}. "
                f"El objetivo visual es: '{objetivo}'. "
                "Observa la imagen. "
                "Si ya cumple bien el objetivo, responde exactamente: APROBADA. "
                "Si necesita mejoras, escribe una sola instrucción breve y clara "
                "para editarla."
            ),
        ],
    )
    return (respuesta.text or "").strip()


def ejecutar_bucle(objetivo: str) -> None:
    print("Generando imagen inicial...")
    imagen_actual = generar_imagen(
        f"Ilustración limpia y detallada de: {objetivo}"
    )
    imagen_actual.save("iteracion_0.png")

    for numero in range(1, MAX_ITERACIONES + 1):
        print(f"[Iteración {numero}] Evaluando...")
        decision = evaluar_y_editar(objetivo, imagen_actual)
        print(f"[Iteración {numero}] Evaluación: {decision}")

        if decision.upper() == "APROBADA":
            break

        print(f"[Iteración {numero}] Editando...")
        imagen_actual = editar_imagen(imagen_actual, decision)
        imagen_actual.save(f"iteracion_{numero}.png")

    imagen_actual.save("resultado_final.png")
    print("Proceso terminado.")
    print("Imagen guardada en: resultado_final.png")


if __name__ == "__main__":
    ejecutar_bucle(
        "un zorro leyendo un libro bajo una lámpara cálida "
        "en estilo acuarela"
    )
