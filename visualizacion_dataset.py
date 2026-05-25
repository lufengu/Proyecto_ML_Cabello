# Este código se encarga de visualizar el dataset de imágenes de cabello utilizando técnicas estadísticas básicas, PCA tradicional sobre píxeles crudos y t-SNE avanzado sobre características extraídas por una CNN personalizada. Se generan gráficos para analizar la distribución de los datos y se aplica K-Means para comparar enfoques. Al final, se muestra una tabla comparativa de pureza del clustering avanzado.

import os
import json
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.decomposition import PCA  # Restaurado para el análisis inicial
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE  
from sklearn.cluster import KMeans
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.layers import GlobalAveragePooling2D

# CONFIGURACIÓN

DATASET = "./data/entrenamiento"
MODELO_PATH = "./modelo/modelo_cabello.keras"
CLASES_PATH = "./modelo/clases.json"
altura, longitud = 224, 224

# 1. CARGAR EL MODELO Y CONFIGURAR EXTRACTOR SEGURO (KERAS 3)
if not os.path.exists(MODELO_PATH):
    raise FileNotFoundError(f"❌ No se encontró el modelo en {MODELO_PATH}. ¿Ya entrenaste?")

print("🧠 Cargando tu CNN entrenada para extraer características profundas...")
modelo_completo = load_model(MODELO_PATH)

extractor = Sequential()
for layer in modelo_completo.layers:
    extractor.add(layer)
    if isinstance(layer, GlobalAveragePooling2D):
        break  

with open(CLASES_PATH, 'r') as f:
    class_indices = json.load(f)
clases_ordenadas = [k for k, v in sorted(class_indices.items(), key=lambda item: item[1])]

# 2. PROCESAMIENTO ESTADÍSTICO Y EXTRACCIÓN DE EMBEDDINGS
brillos = []
contrastes = []
anchos = []
altos = []
categorias = []
cantidades = []

X_deep = []
y_deep = []
X_raw_pixels = []  # Para el PCA tradicional de imágenes crudas

print("📂 Procesando imágenes del dataset...")
for carpeta in clases_ordenadas:
    ruta_carpeta = os.path.join(DATASET, carpeta)
    if os.path.isdir(ruta_carpeta):
        archivos = [f for f in os.listdir(ruta_carpeta) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        
        categorias.append(carpeta)
        cantidades.append(len(archivos))
        
        for archivo in archivos:
            ruta_img = os.path.join(ruta_carpeta, archivo)
            try:
                # Análisis estadístico tradicional
                img = Image.open(ruta_img)
                ancho, alto = img.size
                img_gray = img.convert("L")
                arr_gray = np.array(img_gray)
                
                brillos.append(np.mean(arr_gray))
                contrastes.append(np.std(arr_gray))
                anchos.append(ancho)
                altos.append(alto)
                
                # Guardar pixeles en miniatura para el PCA tradicional
                img_resized = img_gray.resize((40, 40))  
                X_raw_pixels.append(np.array(img_resized).flatten())
                
                # Preparación para la Red Neuronal
                img_prep = load_img(ruta_img, target_size=(altura, longitud))
                x_arr = img_to_array(img_prep) / 255.0
                x_arr = np.expand_dims(x_arr, axis=0)
                
                features = extractor.predict(x_arr, verbose=0)
                X_deep.append(features.flatten())
                y_deep.append(carpeta)
                
            except Exception as e:
                print(f"⚠️ Error procesando: {ruta_img}")

X_deep = np.array(X_deep)
X_raw_pixels = np.array(X_raw_pixels)

# 3. GRÁFICOS ESTADÍSTICOS BÁSICOS
print("\n📊 Generando gráficas estadísticas del dataset...")

# Gráfico de Barras
plt.figure(figsize=(8, 5))
plt.bar(categorias, cantidades, color='skyblue', edgecolor='black')
plt.title("Cantidad de imágenes por tipo de cabello", fontsize=12, pad=10)
plt.xlabel("Tipo de cabello")
plt.ylabel("Cantidad")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# Histograma
plt.figure(figsize=(8, 5))
plt.hist(brillos, bins=30, color='purple', alpha=0.7, edgecolor='black')
plt.title("Histograma del brillo promedio", fontsize=12, pad=10)
plt.xlabel("Brillo")
plt.ylabel("Frecuencia")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# Boxplot
plt.figure(figsize=(6, 5))
plt.boxplot(brillos, patch_artist=True, boxprops=dict(facecolor="lightgreen"))
plt.title("Distribución del brillo promedio (Boxplot)", fontsize=12, pad=10)
plt.ylabel("Nivel de Brillo")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# Matriz de Correlación
df_stats = pd.DataFrame({"Brillo": brillos, "Contraste": contrastes, "Ancho": anchos, "Alto": altos})
plt.figure(figsize=(7, 5))
sns.heatmap(df_stats.corr(), annot=True, cmap='viridis', fmt=".2f", square=True)
plt.title("Matriz de Correlación de Atributos Físicos", fontsize=12, pad=15)
plt.tight_layout()
plt.show()

# 4. ENFOQUE ANTERIOR: PCA Y K-MEANS TRADICIONAL (Píxeles crudos)
print("\n📉 Ejecutando reducción PCA tradicional sobre píxeles directos...")
scaler_pca = StandardScaler()
X_raw_scaled = scaler_pca.fit_transform(X_raw_pixels)

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_raw_scaled)

# Gráfica PCA original (La nube mezclada)
plt.figure(figsize=(10, 7))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y_deep, palette='Set2', alpha=0.6, s=40)
plt.title("PCA - Distribución de tipos de cabello (Píxeles Crudos)", fontsize=14)
plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")
plt.legend(title="Tipo de Cabello")
plt.tight_layout()
plt.show()

# K-Means sobre el espacio PCA lineal
print("🤖 Aplicando K-Means tradicional sobre el espacio PCA...")
kmeans_pca = KMeans(n_clusters=5, random_state=42, n_init=10)
clusters_pca = kmeans_pca.fit_predict(X_pca)

plt.figure(figsize=(10, 7))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters_pca, cmap='viridis', alpha=0.7, s=40)
plt.title("K-Means aplicado a imágenes de cabello (Espacio PCA)", fontsize=14)
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.tight_layout()
plt.show()

# 5. NUEVO ENFOQUE: t-SNE AVANZADO CON DEEP LEARNING
print("\n🔮 Aplicando t-SNE sobre las características de la Red Neuronal...")
scaler_deep = StandardScaler()
X_deep_scaled = scaler_deep.fit_transform(X_deep)

tsne = TSNE(n_components=2, perplexity=30, random_state=42)
X_tsne = tsne.fit_transform(X_deep_scaled)

# Gráfica t-SNE (Las islas inteligentes)
plt.figure(figsize=(10, 7))
sns.scatterplot(x=X_tsne[:, 0], y=X_tsne[:, 1], hue=y_deep, palette='Set2', alpha=0.8, s=50, edgecolor='w')
plt.title("Visualización t-SNE Inteligente - Características de la CNN", fontsize=14, pad=15)
plt.xlabel("Dimensión t-SNE 1")
plt.ylabel("Dimensión t-SNE 2")
plt.legend(title="Tipo de Cabello", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, linestyle='--', alpha=0.3)
plt.tight_layout()
plt.show()

# K-Means sobre proyecciones t-SNE
print("🤖 Aplicando K-Means sobre el mapa de características de la CNN...")
kmeans_tsne = KMeans(n_clusters=5, random_state=42, n_init=10)
clusters_tsne = kmeans_tsne.fit_predict(X_tsne)

plt.figure(figsize=(10, 7))
plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=clusters_tsne, cmap='viridis', alpha=0.7, s=50, edgecolor='k')
plt.title("K-Means sobre proyecciones t-SNE de la CNN", fontsize=14, pad=15)
plt.xlabel("Dimensión t-SNE 1")
plt.ylabel("Dimensión t-SNE 2")
plt.grid(True, linestyle='--', alpha=0.3)
plt.tight_layout()
plt.show()

# 6. TABLA COMPARATIVA DE PUREZA
resultado = pd.DataFrame({"ClaseReal": y_deep, "Cluster_tSNE": clusters_tsne})
print("\n📊 Matriz de Confusión del Clustering Avanzado (t-SNE + CNN):\n")
print(pd.crosstab(resultado["Cluster_tSNE"], resultado["ClaseReal"]))