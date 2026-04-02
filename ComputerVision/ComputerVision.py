
from ultralytics import YOLO
import cv2
import json
import os

# Cargamos el modelo YOLO
model = YOLO("best.pt")

# Especificamos el path de la imagen
source = "./Inputs/IMG_5108.jpg"

# Realizamos la inferencia de YOLO
Salida = model(source)

# Extraemos los objetos detectados en un arreglo
detected = []
if len(Salida) > 0:
    res = Salida[0]
    boxes = getattr(res, "boxes", None)
    if boxes is not None:
        try:
            cls_ids = boxes.cls
            # Intentar convertir a lista de enteros
            try:
                cls_list = cls_ids.cpu().numpy().astype(int).tolist()
            except Exception:
                try:
                    cls_list = cls_ids.tolist()
                except Exception:
                    cls_list = []

            for cid in cls_list:
                name = model.names[int(cid)] if hasattr(model, 'names') and int(cid) in model.names else str(cid)
                detected.append(name)
        except Exception:
            pass

# Eliminar duplicados manteniendo el orden
detected = list(dict.fromkeys(detected))

#print("Esto es la salida:", Salida)
print("Esta es la lista de los objetos detectados: ", detected)

# Guardar la lista de objetos detectados en un archivo JSON
output_dir = "./Outputs"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "detected.json")
try:
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"detected": detected}, f, ensure_ascii=False, indent=2)
    print(f"Los objetos detectados se han guardado en:  {output_path}")
except Exception as e:
    print("Error al guardar el archivo JSON:", e)
