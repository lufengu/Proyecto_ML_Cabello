# Este código se encarga de limpiar una carpeta de imágenes eliminando archivos que no sean .jpg o .png, y luego renombrando los archivos restantes a un formato secuencial (imagen1.jpg, imagen2.png, etc.). Se utiliza la biblioteca pathlib para manejar las rutas de manera eficiente y se incluyen mensajes informativos para el usuario durante el proceso.

import os
from pathlib import Path

def limpiar_y_renombrar_imagenes(ruta_carpeta):
    
    # Convertir a Path para mejor manejo
    carpeta = Path(ruta_carpeta)
    
    # Validar que la carpeta existe
    if not carpeta.exists():
        print(f"❌ La carpeta '{ruta_carpeta}' no existe")
        return
    
    if not carpeta.is_dir():
        print(f"❌ '{ruta_carpeta}' no es una carpeta")
        return
    
    # Extensiones válidas
    extensiones_validas = {'.jpg', '.jpeg', '.png'}
    
    # Obtener archivos (sin carpetas)
    archivos = [f for f in carpeta.iterdir() if f.is_file()]
    
    if not archivos:
        print(f"⚠️  No hay archivos en la carpeta '{ruta_carpeta}'")
        return
    
    print(f"📁 Procesando carpeta: {ruta_carpeta}\n")
    
    # PASO 1: Eliminar archivos que NO son .jpg o .png
    eliminados = 0
    for archivo in archivos:
        extension = archivo.suffix.lower()
        if extension not in extensiones_validas:
            try:
                archivo.unlink()
                print(f"🗑️  Eliminado: {archivo.name}")
                eliminados += 1
            except Exception as e:
                print(f"❌ Error al eliminar {archivo.name}: {e}")
    
    print(f"\n✅ Eliminados {eliminados} archivo(s)\n")
    
    # PASO 2: Obtener archivos válidos nuevamente
    archivos_validos = sorted([f for f in carpeta.iterdir() if f.is_file() and f.suffix.lower() in extensiones_validas])
    
    if not archivos_validos:
        print("⚠️  No hay archivos válidos después de la purga")
        return
    
    # PASO 3: Renombrar archivos (usando nombres temporales para evitar conflictos)
    print("📝 Renombrando archivos:\n")
    
    # Primer paso: renombrar a nombres temporales únicos
    archivos_temporales = []
    for numero, archivo in enumerate(archivos_validos, 1):
        extension = archivo.suffix.lower()
        nombre_temporal = f"_TEMP_{numero}{extension}"
        ruta_temporal = carpeta / nombre_temporal
        
        try:
            archivo.rename(ruta_temporal)
            archivos_temporales.append((nombre_temporal, numero, extension))
        except Exception as e:
            print(f"❌ Error al crear temporal para {archivo.name}: {e}")
    
    # Segundo paso: renombrar de temporales a nombres finales
    for nombre_temporal, numero, extension in archivos_temporales:
        ruta_temporal = carpeta / nombre_temporal
        nuevo_nombre = f"imagen{numero}{extension}"
        nueva_ruta = carpeta / nuevo_nombre
        
        try:
            ruta_temporal.rename(nueva_ruta)
            print(f"✏️  {nombre_temporal} → {nuevo_nombre}")
        except Exception as e:
            print(f"❌ Error al renombrar {nombre_temporal}: {e}")
    
    print(f"\n✅ Proceso completado: {len(archivos_validos)} archivos renombrados")


if __name__ == "__main__":
    # Solicitar ruta de la carpeta al usuario
    ruta = input("Ingresa la ruta de la carpeta a limpiar y renombrar: ").strip()
    limpiar_y_renombrar_imagenes(ruta)
