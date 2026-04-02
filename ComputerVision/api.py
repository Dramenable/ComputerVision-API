from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from ultralytics import YOLO
import cv2
import numpy as np
import os
import json

app = FastAPI()

# Cargar el modelo una sola vez al iniciar la API.
# Nota: cargar el modelo en cada request sería muy lento.
model = YOLO("best.pt")

output_dir = "./Outputs"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "detected.json")


def extract_detected(results):
    """Extrae una lista de nombres de clases detectadas desde el resultado de YOLO.

    - `results` es el objeto devuelto por `model(img)` en Ultralytics.
    - Este helper intenta leer `results[0].boxes.cls` (ids de clases) y mapearlos
      a nombres usando `model.names`.
    - Devuelve una lista sin duplicados, manteniendo el orden de aparición.
    """
    detected = []
    if len(results) > 0:
        res = results[0]
        boxes = getattr(res, "boxes", None)
        if boxes is not None:
            try:
                cls_ids = boxes.cls
                try:
                    cls_list = cls_ids.cpu().numpy().astype(int).tolist()
                except Exception:
                    try:
                        cls_list = cls_ids.tolist()
                    except Exception:
                        cls_list = []

                for cid in cls_list:
                    # `model.names` es un diccionario {id_clase: "nombre"}
                    name = model.names[int(cid)] if hasattr(model, 'names') and int(cid) in model.names else str(cid)
                    detected.append(name)
            except Exception:
                # Si por cualquier razón cambia la estructura del resultado (según versión)
                # evitamos romper la API y devolvemos lo que se haya podido extraer.
                pass

    # Eliminar duplicados manteniendo el orden
    detected = list(dict.fromkeys(detected))
    return detected


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    """Recibe una imagen y devuelve un JSON con las clases detectadas.

    Request:
    - Method: POST
    - Content-Type: multipart/form-data
    - Field: `file` (archivo de imagen)

    Response:
    - 200: {"detected": ["class1", "class2", ...]}
    - 400/422: error de validación/imagen inválida
    - 500: error interno (guardar JSON, etc.)
    """
    # Validación rápida: el cliente debe enviar un archivo cuyo content-type sea image/*
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo enviado no es una imagen")

    # Leemos el contenido del archivo subido (bytes)
    contents = await file.read()
    # Convertimos bytes -> numpy array para que OpenCV pueda decodificarlo
    nparr = np.frombuffer(contents, np.uint8)
    # Decodificamos la imagen (por ejemplo jpg/png) a matriz BGR (OpenCV)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="No se pudo leer la imagen enviada")

    # Inferencia: pasamos la imagen al modelo YOLO
    results = model(img)
    # Convertimos el resultado del modelo a una lista simple de nombres
    detected = extract_detected(results)

    # Persistencia: guardamos el último resultado también en disco
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({"detected": detected}, f, ensure_ascii=False, indent=2)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al guardar JSON: {e}")

    # Respuesta al cliente (sin necesidad de llamar a /detected)
    return JSONResponse(content={"detected": detected})


@app.get("/detected")
def get_detected():
    """Devuelve el contenido del último `detected.json` generado.

    Útil si quieres consultar el último resultado sin volver a enviar una imagen.
    """
    if not os.path.exists(output_path):
        raise HTTPException(status_code=404, detail="No existe detected.json")
    try:
        with open(output_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return JSONResponse(content=data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al leer JSON: {e}")
