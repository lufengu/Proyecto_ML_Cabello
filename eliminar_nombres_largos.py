# Este código se encarga de eliminar archivos con nombres excesivamente largos (más de 100 caracteres) en las subcarpetas de un directorio específico. Se utiliza la biblioteca os para navegar por las carpetas y eliminar los archivos que cumplen con la condición, asegurando que el proceso sea eficiente y manejando posibles errores durante la eliminación.

import os
import shutil

data_dir = './data/entrenamiento'

# Iterar sobre todas las categorías
for category in os.listdir(data_dir):
    category_path = os.path.join(data_dir, category)
    if not os.path.isdir(category_path):
        continue
    
    print(f"Procesando categoría: {category}")
    
    # Usar scandir para mayor compatibilidad
    try:
        entries = os.scandir(category_path)
        for entry in entries:
            if entry.is_file():
                filename = entry.name
                if len(filename) > 100:
                    try:
                        os.remove(entry.path)
                        print(f"  ✓ Eliminado: {filename}")
                    except Exception as e:
                        print(f"  ✗ Error al eliminar {filename}: {e}")
    except Exception as e:
        print(f"Error procesando {category}: {e}")

print("\nProceso completado.")
