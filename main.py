from io import BytesIO
from google import genai
from google.genai import types
from google.colab import userdata
from PIL import Image

client = genai.Client(api_key=userdata.get("GEMINI_API_KEY"))
MODELO_IMAGEN = "gemini-2.5-flash-image"
MODELO_REVISION = "gemini-2.5-flash"

def generar(prompt):
    resp = client.models.generate_content(
        model=MODELO_IMAGEN,
        contents=prompt,
        config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
    )
    for p in resp.candidates[0].content.parts:
        if p.inline_data:
            return Image.open(BytesIO(p.inline_data.data))
    raise RuntimeError("No llegó imagen.")

def editar(img, instruccion):
    resp = client.models.generate_content(
        model=MODELO_IMAGEN,
        contents=[img, instruccion],
        config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
    )
    for p in resp.candidates[0].content.parts:
        if p.inline_data:
            return Image.open(BytesIO(p.inline_data.data))
    raise RuntimeError("No llegó imagen editada.")

def revisar(objetivo, img):
    resp = client.models.generate_content(
        model=MODELO_REVISION,
        contents=[img, f"Objetivo: '{objetivo}'. Si ya cumple bien, responde exactamente APROBADA. Si no, da una orden corta para editarla."],
    )
    return (resp.text or "").strip()

objetivo = "un gato negro con lentes en estilo caricatura"
img = generar(objetivo)
display(img)

for i in range(2):
    orden = revisar(objetivo, img)
    print("Revisión:", orden)
    if orden == "APROBADA":
        break
    img = editar(img, orden)
    display(img)
