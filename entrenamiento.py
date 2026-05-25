#este código es para entrenar el modelo de clasificación de texturas de cabello utilizando una CNN personalizada.
# Incluye preprocesamiento de imágenes, arquitectura de la red, entrenamiento y generación automática de una gráfica de rendimiento (accuracy) al finalizar el entrenamiento. El modelo se guarda en formato .keras junto con un JSON que mapea las clases para asegurar predicciones correctas en el futuro.

import os
import json
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Dropout, Dense, GlobalAveragePooling2D
from tensorflow.keras import backend as K

# Limpiar sesiones previas de Keras para liberar memoria RAM/VRAM
K.clear_session()

# Rutas del dataset
data_entrenamiento = './data/entrenamiento'
data_validacion = './data/validacion'

# Parámetros de entrenamiento
epocas = 50
altura, longitud = 224, 224
batch_size = 32
clases = 5
lr = 0.0003  

# Preprocesamiento
entrenamiento_datagen = ImageDataGenerator(
    rescale=1./255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    rotation_range=15
)

validacion_datagen = ImageDataGenerator(rescale=1./255)

# Carga dinámica de imágenes desde los directorios
imagen_entrenamiento = entrenamiento_datagen.flow_from_directory(
    data_entrenamiento,
    target_size=(altura, longitud),
    batch_size=batch_size,
    class_mode='categorical'
)

imagen_validacion = validacion_datagen.flow_from_directory(
    data_validacion,
    target_size=(altura, longitud),
    batch_size=batch_size,
    class_mode='categorical'
)

# Crear directorio de salida para el modelo si no existe
model_dir = './modelo'
if not os.path.exists(model_dir):
    os.makedirs(model_dir)

# Guardamos el orden real de las carpetas en un JSON para asegurar predicciones correctas
with open(os.path.join(model_dir, 'clases.json'), 'w') as f:
    json.dump(imagen_entrenamiento.class_indices, f)

print("\n✅ Clases reales encontradas por Keras:", imagen_entrenamiento.class_indices)

# ARQUITECTURA DE LA CNN MEJORADA PARA TEXTURAS 
cnn = Sequential([
    Input(shape=(altura, longitud, 3)),
    
    Conv2D(32, (3, 3), padding='same', activation='relu'),
    MaxPooling2D((2, 2)),
    
    Conv2D(64, (3, 3), padding='same', activation='relu'),
    MaxPooling2D((2, 2)),
    
    Conv2D(128, (3, 3), padding='same', activation='relu'),
    MaxPooling2D((2, 2)),
    
    Conv2D(256, (3, 3), padding='same', activation='relu'),  
    MaxPooling2D((2, 2)),
    
    # GlobalAveragePooling2D extrae el promedio de las texturas evitando el "efecto memoria" de Flatten
    GlobalAveragePooling2D(), 
    
    Dense(256, activation='relu'),
    Dropout(0.4),
    Dense(clases, activation='softmax')
])

# Compilación del modelo
cnn.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=lr),
    metrics=['accuracy']
)

# PROCESO DE ENTRENAMIENTO 
# Keras calcula los pasos por época automáticamente para no ignorar fotos
historial = cnn.fit(
    imagen_entrenamiento,
    epochs=epocas,
    validation_data=imagen_validacion
)

# Guardar el modelo entrenado completo (.keras guarda arquitectura, pesos y configuración)
cnn.save(os.path.join(model_dir, 'modelo_cabello.keras'))
print("\n✅ Modelo y diccionario de clases guardados correctamente.")

# GENERACIÓN AUTOMÁTICA DE LA GRÁFICA DE RENDIMIENTO (ACCURACY)
print("\n📊 Generando gráfica de rendimiento...")

plt.figure(figsize=(8, 5))

# Dibujar las curvas de precisión
plt.plot(historial.history['accuracy'], label='Entrenamiento (Accuracy)', color='blue', linewidth=2)
plt.plot(historial.history['val_accuracy'], label='Validación (Val Accuracy)', color='orange', linewidth=2)

# Configuración estética de la gráfica
plt.title('Evolución de la Precisión del Modelo (Accuracy)', fontsize=14, pad=15)
plt.xlabel('Épocas de Entrenamiento', fontsize=12)
plt.ylabel('Precisión (0.0 a 1.0)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=11)

# Guardar la gráfica como imagen PNG de alta calidad
grafica_path = os.path.join(model_dir, 'grafica_accuracy.png')
plt.savefig(grafica_path, dpi=300, bbox_inches='tight')
print(f"✅ Gráfica guardada exitosamente en: {grafica_path}")

# Mostrar la gráfica en pantalla al finalizar
plt.show()