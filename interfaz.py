import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from predecir import clases, predict_image


class AplicacionCabello:
    def __init__(self, root):
        self.root = root
        self.root.title("Clasificador de cabello")
        self.root.geometry("900x620")
        self.root.minsize(760, 540)
        self.root.configure(bg="#f4f1ea")

        self.ruta_imagen = None
        self.imagen_tk = None

        self._crear_estilos()
        self._crear_interfaz()

    def _crear_estilos(self):
        estilos = ttk.Style()
        estilos.theme_use("clam")
        estilos.configure("Principal.TFrame", background="#f4f1ea")
        estilos.configure("Panel.TFrame", background="#ffffff")
        estilos.configure(
            "Titulo.TLabel",
            background="#f4f1ea",
            foreground="#193b3f",
            font=("Georgia", 26, "bold"),
        )
        estilos.configure(
            "Subtitulo.TLabel",
            background="#f4f1ea",
            foreground="#657477",
            font=("Segoe UI", 11),
        )
        estilos.configure(
            "PanelTitulo.TLabel",
            background="#ffffff",
            foreground="#193b3f",
            font=("Segoe UI", 13, "bold"),
        )
        estilos.configure(
            "Resultado.TLabel",
            background="#ffffff",
            foreground="#d06b3c",
            font=("Georgia", 24, "bold"),
        )
        estilos.configure(
            "Normal.TLabel",
            background="#ffffff",
            foreground="#34484b",
            font=("Segoe UI", 10),
        )
        estilos.configure(
            "Accion.TButton",
            background="#d06b3c",
            foreground="#ffffff",
            font=("Segoe UI", 10, "bold"),
            padding=(16, 9),
        )
        estilos.map("Accion.TButton", background=[("active", "#b9552e")])

    def _crear_interfaz(self):
        contenedor = ttk.Frame(self.root, style="Principal.TFrame", padding=28)
        contenedor.pack(fill="both", expand=True)
        contenedor.columnconfigure(0, weight=1)
        contenedor.columnconfigure(1, weight=1)
        contenedor.rowconfigure(2, weight=1)

        ttk.Label(contenedor, text="Clasificador de cabello", style="Titulo.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w"
        )
        ttk.Label(
            contenedor,
            text="Selecciona una imagen para analizar su textura",
            style="Subtitulo.TLabel",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 24))

        panel_imagen = ttk.Frame(contenedor, style="Panel.TFrame", padding=20)
        panel_imagen.grid(row=2, column=0, sticky="nsew", padx=(0, 12))
        panel_imagen.columnconfigure(0, weight=1)
        panel_imagen.rowconfigure(1, weight=1)

        ttk.Label(panel_imagen, text="Imagen", style="PanelTitulo.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        self.previsualizacion = tk.Label(
            panel_imagen,
            text="Aún no has seleccionado una imagen",
            bg="#eef0ed",
            fg="#657477",
            font=("Segoe UI", 11),
            compound="center",
        )
        self.previsualizacion.grid(row=1, column=0, sticky="nsew", pady=16)
        self.previsualizacion.bind("<Configure>", self._actualizar_previsualizacion)

        acciones = ttk.Frame(panel_imagen, style="Panel.TFrame")
        acciones.grid(row=2, column=0, sticky="ew")
        acciones.columnconfigure(0, weight=1)
        acciones.columnconfigure(1, weight=1)
        ttk.Button(acciones, text="Abrir imagen", command=self._seleccionar_imagen).grid(
            row=0, column=0, sticky="ew", padx=(0, 6)
        )
        ttk.Button(
            acciones,
            text="Analizar imagen",
            style="Accion.TButton",
            command=self._analizar_imagen,
        ).grid(row=0, column=1, sticky="ew", padx=(6, 0))

        self.nombre_imagen = ttk.Label(
            panel_imagen, text="", style="Normal.TLabel", anchor="center"
        )
        self.nombre_imagen.grid(row=3, column=0, sticky="ew", pady=(12, 0))

        panel_resultado = ttk.Frame(contenedor, style="Panel.TFrame", padding=20)
        panel_resultado.grid(row=2, column=1, sticky="nsew", padx=(12, 0))
        panel_resultado.columnconfigure(0, weight=1)

        ttk.Label(panel_resultado, text="Resultado", style="PanelTitulo.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        self.resultado = ttk.Label(
            panel_resultado, text="--", style="Resultado.TLabel", anchor="center"
        )
        self.resultado.grid(row=1, column=0, sticky="ew", pady=(28, 34))

        ttk.Label(
            panel_resultado, text="Probabilidades por clase", style="Normal.TLabel"
        ).grid(row=2, column=0, sticky="w", pady=(0, 12))
        self.barras = ttk.Frame(panel_resultado, style="Panel.TFrame")
        self.barras.grid(row=3, column=0, sticky="ew")
        self.barras.columnconfigure(1, weight=1)
        self._limpiar_resultados()

    def _seleccionar_imagen(self):
        ruta = filedialog.askopenfilename(
            title="Seleccionar imagen de cabello",
            filetypes=[
                ("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("Todos los archivos", "*.*"),
            ],
        )
        if ruta:
            self.ruta_imagen = ruta
            self.nombre_imagen.configure(text=os.path.basename(ruta))
            self._mostrar_imagen()
            self._limpiar_resultados()

    def _mostrar_imagen(self):
        try:
            imagen = Image.open(self.ruta_imagen)
            self._guardar_previsualizacion(imagen)
        except (OSError, ValueError) as error:
            messagebox.showerror("Imagen no válida", f"No se pudo abrir la imagen:\n{error}")
            self.ruta_imagen = None

    def _actualizar_previsualizacion(self, _evento=None):
        if self.ruta_imagen and os.path.exists(self.ruta_imagen):
            self._mostrar_imagen()

    def _guardar_previsualizacion(self, imagen):
        ancho = max(self.previsualizacion.winfo_width() - 20, 220)
        alto = max(self.previsualizacion.winfo_height() - 20, 220)
        imagen.thumbnail((ancho, alto))
        self.imagen_tk = ImageTk.PhotoImage(imagen)
        self.previsualizacion.configure(image=self.imagen_tk, text="")

    def _analizar_imagen(self):
        if not self.ruta_imagen:
            messagebox.showinfo("Selecciona una imagen", "Primero abre una imagen para analizarla.")
            return

        try:
            prediccion = predict_image(self.ruta_imagen)
        except (OSError, ValueError, RuntimeError) as error:
            messagebox.showerror("No se pudo analizar", str(error))
            return

        if prediccion is None:
            messagebox.showerror("No se pudo analizar", "La imagen seleccionada no existe.")
            return

        self.resultado.configure(text=prediccion["clase"].upper())
        for fila, (clase, probabilidad) in enumerate(
            zip(clases, prediccion["probabilidades"])
        ):
            porcentaje = float(probabilidad) * 100
            self.etiquetas[fila].configure(text=f"{porcentaje:.2f}%")
            self.barras_progreso[fila]["value"] = porcentaje

    def _limpiar_resultados(self):
        self.resultado.configure(text="--")
        self.etiquetas = []
        self.barras_progreso = []
        for widget in self.barras.winfo_children():
            widget.destroy()

        for fila, clase in enumerate(clases):
            ttk.Label(self.barras, text=clase, style="Normal.TLabel", width=12).grid(
                row=fila, column=0, sticky="w", pady=7
            )
            barra = ttk.Progressbar(
                self.barras, orient="horizontal", mode="determinate", maximum=100
            )
            barra.grid(row=fila, column=1, sticky="ew", padx=10, pady=7)
            etiqueta = ttk.Label(self.barras, text="--", style="Normal.TLabel", width=8)
            etiqueta.grid(row=fila, column=2, sticky="e", pady=7)
            self.barras_progreso.append(barra)
            self.etiquetas.append(etiqueta)


def main():
    root = tk.Tk()
    AplicacionCabello(root)
    root.mainloop()


if __name__ == "__main__":
    main()
