#este archivo se encarga de cargar el modelo entrenado y hacer predicciones sobre nuevas imágenes, asegurando que el orden de las clases sea el mismo que durante el entrenamiento para evitar errores de interpretación. También incluye una función de prueba dinámica para analizar imágenes específicas.


import os
import sys
import numpy as np
import json
from keras.preprocessing.image import load_img, img_to_array
from keras.models import load_model

altura, longitud = 224, 224
modelo_path = './modelo/modelo_cabello.keras'
clases_path = './modelo/clases.json'

# 1. Cargar modelo seguro
if not os.path.exists(modelo_path):
    raise FileNotFoundError(f"No se encontró el modelo en {modelo_path}. ¿Ya entrenaste?")
cnn = load_model(modelo_path)

# 2. Cargar las clases en el orden EXACTO del entrenamiento
if os.path.exists(clases_path):
    with open(clases_path, 'r') as f:
        class_indices = json.load(f)
    # Reconstruir la lista ordenada por su índice (0, 1, 2...)
    clases = [k for k, v in sorted(class_indices.items(), key=lambda item: item[1])]
else:
    print("⚠️ Advertencia: No se encontró clases.json. Usando orden alfabético por defecto.")
    clases = ["afro", "liso", "ondulado", "rasta", "rizado"]

def predict_image(file):
    if not os.path.exists(file):
        print(f"❌ Error: El archivo '{file}' no existe")
        return None

    # Cargar y procesar imagen
    x = load_img(file, target_size=(altura, longitud))
    x = img_to_array(x)
    x = x / 255.0  # Normalización idéntica al entrenamiento
    x = np.expand_dims(x, axis=0)

    # Predicción
    prediccion = cnn.predict(x, verbose=0)
    resultado = prediccion[0]
    indice = np.argmax(resultado)

    return {
        "archivo": os.path.basename(file),
        "probabilidades": resultado,
        "indice": indice,
        "clase": clases[indice],
    }


def print_prediction(prediccion):
    if prediccion is None:
        return

    print(f"\nAnálisis para: {prediccion['archivo']}")
    print("-------------------------")
    print("Probabilidades:")
    for clase, probabilidad in zip(clases, prediccion["probabilidades"]):
        print(f" * {clase}: {probabilidad * 100:.2f}%")

    print("\nPredicción final:")
    print(f"✅ Tipo de cabello: {prediccion['clase'].upper()}\n")

# Ejecutar desde la terminal, por ejemplo:
# python predecir.py pruebas/rizado.jpg
if len(sys.argv) < 2:
    print("Uso: python predecir.py <imagen> [<otra_imagen> ...]")
else:
    for ruta_imagen in sys.argv[1:]:
        print_prediction(predict_image(ruta_imagen))
