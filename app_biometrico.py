"""
Sistema de Biometria Facial - Interfaz grafica con CustomTkinter

Aplicacion de reconocimiento facial con LBPH (Local Binary Patterns Histograms):

    1. Capturar rostros: guarda fotos de una persona para poder
       reconocerla despues.
    2. Entrenar modelo: usa esas fotos guardadas para crear el
       modelo de reconocimiento (modeloLBPHFace.xml).
    3. Reconocer rostro: usa ese modelo ya entrenado para identificar
       caras en tiempo real desde la camara.
"""
import cv2
import os
import numpy as np
import tkinter as tk
from tkinter import messagebox, simpledialog
import customtkinter as ctk
from PIL import Image, ImageTk

# --- Configuracion general ---
dataPath = 'imagenes'                 # carpeta donde se guardan las fotos, una subcarpeta por persona
modeloPath = 'modeloLBPHFace.xml'     # archivo donde queda guardado el modelo ya entrenado
RUTA_HAAR = 'haarcascade_frontalface_default.xml'  # clasificador que detecta caras dentro de una imagen

faceClassif = cv2.CascadeClassifier(RUTA_HAAR)
if faceClassif.empty():
    raise SystemExit(
        f"No se pudo cargar '{RUTA_HAAR}'. Debe estar en la misma carpeta que este script."
    )

if not os.path.exists(dataPath):
    os.makedirs(dataPath)

# --- Paleta de colores ---
COLOR_FONDO = "#0a0e29"
COLOR_SIDEBAR = "#0a0e29"
COLOR_SEPARADOR = "#1c2550"
COLOR_TARJETA = "#151b3d"
COLOR_BOTON = "#2e4ea6"
COLOR_BOTON_HOVER = "#3d63c9"
COLOR_ROJO = "#c0392b"
COLOR_ROJO_HOVER = "#e05545"
COLOR_CREMA = "#f0e6cf"
COLOR_GRIS = "#8a8f9c"
COLOR_VERDE = "#3cb371"

# --- Estado de la aplicacion ---
# Guardan en que momento esta la app, para que la camara sepa que hacer
cap = None                # objeto de la camara; None significa que esta cerrada
modo = 'inactivo'         # valores posibles: 'inactivo', 'capturar', 'reconocer'
nombre_persona = ''
contador_fotos = 0
face_recognizer = None
lista_personas = []

# --- Ventana principal ---
ctk.set_appearance_mode("dark")

ventana = ctk.CTk()
ventana.title("Sistema de Biometría Facial")
ventana.geometry("1000x700")
ventana.configure(fg_color=COLOR_FONDO)

# --- Barra lateral (navegacion) ---
sidebar = ctk.CTkFrame(ventana, fg_color=COLOR_SIDEBAR, width=230, corner_radius=0)
sidebar.pack(side="left", fill="y")
sidebar.pack_propagate(False)

frame_logo = ctk.CTkFrame(sidebar, fg_color="transparent")
frame_logo.pack(pady=(30, 15), padx=20, fill="x")

lbl_logo_icono = ctk.CTkLabel(frame_logo, text="🪶", font=("Segoe UI Emoji", 28), text_color="#7fa8d9")
lbl_logo_icono.pack(side="left", padx=(0, 10))

lbl_logo_texto = ctk.CTkLabel(frame_logo, text="Sistema de\nBiometría Facial",
                               font=("Segoe UI", 14, "bold"), text_color="white", justify="left")
lbl_logo_texto.pack(side="left")

separador = ctk.CTkFrame(sidebar, height=1, fg_color=COLOR_SEPARADOR)
separador.pack(fill="x", padx=20, pady=(5, 20))


def crear_tarjeta_nav(parent, icono, texto, comando):
    # Boton de navegacion con icono grande arriba y texto abajo, con efecto hover
    tarjeta = ctk.CTkFrame(parent, fg_color=COLOR_BOTON, corner_radius=12, width=190, height=100)
    tarjeta.pack(pady=8, padx=20)
    tarjeta.pack_propagate(False)

    lbl_icono = ctk.CTkLabel(tarjeta, text=icono, font=("Segoe UI Emoji", 28), text_color="white")
    lbl_icono.pack(pady=(16, 4))

    lbl_texto = ctk.CTkLabel(tarjeta, text=texto, font=("Segoe UI", 12, "bold"), text_color="white")
    lbl_texto.pack()

    def al_hacer_clic(_evento=None):
        comando()

    def al_entrar(_evento=None):
        tarjeta.configure(fg_color=COLOR_BOTON_HOVER)

    def al_salir(_evento=None):
        tarjeta.configure(fg_color=COLOR_BOTON)

    for widget in (tarjeta, lbl_icono, lbl_texto):
        widget.bind("<Button-1>", al_hacer_clic)
        widget.bind("<Enter>", al_entrar)
        widget.bind("<Leave>", al_salir)

    return tarjeta


# --- Panel principal (derecha) ---
panel_derecho = ctk.CTkFrame(ventana, fg_color=COLOR_FONDO, corner_radius=0)
panel_derecho.pack(side="left", fill="both", expand=True)

# Tarjeta: seleccion de camara
frame_camara = ctk.CTkFrame(panel_derecho, fg_color=COLOR_TARJETA, corner_radius=12)
frame_camara.pack(fill="x", padx=20, pady=(20, 10))

lbl_camara_titulo = ctk.CTkLabel(frame_camara, text="Cámara:", font=("Segoe UI", 14, "bold"), text_color="white")
lbl_camara_titulo.pack(anchor="w", padx=15, pady=(15, 5))

VALORES_CAMARA = ["0", "1", "2", "3"]
indice_camara = tk.StringVar(value=VALORES_CAMARA[0])
combo_camara = ctk.CTkComboBox(frame_camara, variable=indice_camara, values=VALORES_CAMARA,
                                width=280, state="readonly",
                                fg_color=COLOR_CREMA, text_color="#2b2b2b",
                                button_color=COLOR_CREMA, button_hover_color="#e5dcc3",
                                dropdown_fg_color=COLOR_CREMA, dropdown_text_color="#2b2b2b",
                                border_width=0)
combo_camara.pack(anchor="w", padx=15, pady=(0, 12))


def indice_camara_actual():
    return int(indice_camara.get())


def probar_camara():
    # Muestra una vista previa corta para confirmar el indice de camara elegido
    idx = indice_camara_actual()
    prueba = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not prueba.isOpened():
        messagebox.showerror("Sin cámara", f"No se pudo abrir la cámara {idx}.")
        return

    ventana_preview = f"Vista previa - camara {idx}"
    while True:
        ret, frame = prueba.read()
        if not ret:
            messagebox.showerror("Sin imagen", f"La cámara {idx} no entrega imagen.")
            break
        cv2.imshow(ventana_preview, frame)
        cv2.waitKey(1)
        if cv2.getWindowProperty(ventana_preview, cv2.WND_PROP_VISIBLE) < 1:
            break

    prueba.release()
    cv2.destroyAllWindows()


btn_probar_camara = ctk.CTkButton(frame_camara, text="Probar cámara", command=probar_camara,
                                   fg_color=COLOR_BOTON, hover_color=COLOR_BOTON_HOVER,
                                   corner_radius=8, font=("Segoe UI", 11, "bold"))
btn_probar_camara.pack(anchor="w", padx=15, pady=(0, 15))

# Fila de estado (punto de color + texto)
frame_estado = ctk.CTkFrame(panel_derecho, fg_color="transparent")
frame_estado.pack(fill="x", padx=25, pady=(0, 10))

lbl_estado_titulo = ctk.CTkLabel(frame_estado, text="Estado:", font=("Segoe UI", 13, "bold"), text_color="white")
lbl_estado_titulo.pack(side="left")

lbl_estado_punto = ctk.CTkLabel(frame_estado, text="●", font=("Segoe UI", 13), text_color=COLOR_GRIS)
lbl_estado_punto.pack(side="left", padx=(8, 4))

lbl_estado = ctk.CTkLabel(frame_estado, text="Inactivo", font=("Segoe UI", 13), text_color="#cccccc")
lbl_estado.pack(side="left")


def set_estado(texto, color=COLOR_GRIS):
    lbl_estado.configure(text=texto)
    lbl_estado_punto.configure(text_color=color)


# Area donde se dibuja cada fotograma de la camara
frame_video = ctk.CTkFrame(panel_derecho, fg_color=COLOR_TARJETA, corner_radius=12)
frame_video.pack(fill="both", expand=True, padx=25, pady=(0, 10))

lbl_video = tk.Label(frame_video, bg="black")
lbl_video.pack(fill="both", expand=True, padx=10, pady=10)

# Tarjeta: resultado del reconocimiento
frame_resultado = ctk.CTkFrame(panel_derecho, fg_color="transparent")
frame_resultado.pack(fill="x", padx=25, pady=(0, 20))

lbl_resultado_titulo = ctk.CTkLabel(frame_resultado, text="Resultado:", font=("Segoe UI", 14, "bold"),
                                     text_color="white")
lbl_resultado_titulo.pack(anchor="w")

lbl_resultado = ctk.CTkLabel(frame_resultado, text="Esperando datos de biometría facial.",
                              font=("Segoe UI", 12), text_color="#cccccc", justify="left", anchor="w")
lbl_resultado.pack(anchor="w", pady=(2, 0), fill="x")


def mostrar_placeholder():
    # Imagen estatica mostrada mientras la camara esta apagada
    placeholder = np.full((480, 640, 3), 210, dtype=np.uint8)
    img = Image.fromarray(placeholder)
    imgtk = ImageTk.PhotoImage(image=img)
    lbl_video.imgtk = imgtk
    lbl_video.configure(image=imgtk)


# --- Paso 1: capturar rostros ---
def iniciar_captura():
    # Pide el nombre, crea su carpeta y activa el modo 'capturar'
    global cap, modo, nombre_persona, contador_fotos

    nombre_persona = simpledialog.askstring("Nueva persona", "Nombre de la persona:")
    if not nombre_persona:
        return  # se cancela si no se escribe ningun nombre

    personPath = os.path.join(dataPath, nombre_persona)
    if not os.path.exists(personPath):
        os.makedirs(personPath)
        print('Carpeta creada:', personPath)

    contador_fotos = 0
    modo = 'capturar'
    set_estado(f"Capturando fotos de {nombre_persona} (0/300)", COLOR_BOTON_HOVER)
    lbl_resultado.configure(text=f"Capturando rostros de {nombre_persona}...")

    if cap is None:
        cap = cv2.VideoCapture(indice_camara_actual(), cv2.CAP_DSHOW)

    actualizar_frame()


# --- Paso 2: entrenar el modelo ---
def iniciar_entrenamiento():
    # Lee las fotos, las etiqueta por carpeta, entrena LBPH y guarda el .xml
    global face_recognizer

    set_estado("Entrenando modelo, espera un momento...", COLOR_BOTON_HOVER)
    ventana.update()  # refresca la ventana antes de empezar el trabajo pesado

    peopleList = os.listdir(dataPath)
    labels = []
    facesData = []
    label = 0

    for nameDir in peopleList:
        personPath = os.path.join(dataPath, nameDir)
        for fileName in os.listdir(personPath):
            labels.append(label)
            facesData.append(cv2.imread(os.path.join(personPath, fileName), 0))
        label += 1

    if len(facesData) == 0:
        messagebox.showwarning("Sin datos", "Todavía no hay fotos capturadas.")
        set_estado("Inactivo")
        return

    face_recognizer = cv2.face.LBPHFaceRecognizer_create()
    face_recognizer.train(facesData, np.array(labels))
    face_recognizer.write(modeloPath)

    set_estado("Modelo entrenado y guardado correctamente", COLOR_VERDE)
    lbl_resultado.configure(text="Modelo entrenado y guardado como modeloLBPHFace.xml")
    messagebox.showinfo("Listo", "El modelo se entrenó y se guardó como modeloLBPHFace.xml")


# --- Paso 3: reconocer rostros ---
def iniciar_reconocimiento():
    # Carga el modelo entrenado y activa el modo 'reconocer'
    global cap, modo, face_recognizer, lista_personas

    if not os.path.exists(modeloPath):
        messagebox.showwarning("Falta el modelo", "Primero debes entrenar el modelo (paso 2).")
        return

    face_recognizer = cv2.face.LBPHFaceRecognizer_create()
    face_recognizer.read(modeloPath)
    lista_personas = os.listdir(dataPath)

    modo = 'reconocer'
    set_estado("Reconociendo rostros...", COLOR_VERDE)
    lbl_resultado.configure(text="Buscando rostros...")

    if cap is None:
        cap = cv2.VideoCapture(indice_camara_actual(), cv2.CAP_DSHOW)

    actualizar_frame()


def detener():
    # Apaga la camara y deja la app inactiva
    global cap, modo
    modo = 'inactivo'
    if cap is not None:
        cap.release()
        cap = None
    mostrar_placeholder()
    set_estado("Inactivo")
    lbl_resultado.configure(text="Esperando datos de biometría facial.")


def actualizar_frame():
    # Ciclo de video: lee, procesa, muestra y se reprograma cada 15ms
    global cap, modo, contador_fotos

    if modo == 'inactivo' or cap is None:
        return

    ret, frame = cap.read()
    if not ret:
        detener()
        return

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = faceClassif.detectMultiScale(gray, 1.3, 5)

    if modo == 'capturar':
        personPath = os.path.join(dataPath, nombre_persona)
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            rostro = gray[y:y + h, x:x + w]
            rostro = cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(os.path.join(personPath, f'rostro_{contador_fotos}.jpg'), rostro)
            contador_fotos += 1

        set_estado(f"Capturando fotos de {nombre_persona} ({contador_fotos}/300)", COLOR_BOTON_HOVER)

        if contador_fotos >= 300:
            messagebox.showinfo("Listo", f"Se capturaron 300 fotos de {nombre_persona}")
            detener()
            return

    elif modo == 'reconocer':
        nombres_detectados = []
        for (x, y, w, h) in faces:
            rostro = gray[y:y + h, x:x + w]
            rostro = cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_CUBIC)
            resultado = face_recognizer.predict(rostro)

            if resultado[1] < 70:
                nombre = lista_personas[resultado[0]]
                color = (0, 255, 0)
            else:
                nombre = "Desconocido"
                color = (0, 0, 255)

            nombres_detectados.append(nombre)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, nombre, (x, y - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(frame, str(resultado), (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

        if nombres_detectados:
            lbl_resultado.configure(text="Detectado(s): " + ", ".join(nombres_detectados))
        else:
            lbl_resultado.configure(text="Ningún rostro detectado.")

    # OpenCV guarda el color en formato BGR, pero Tkinter/Pillow necesitan RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb)
    imgtk = ImageTk.PhotoImage(image=img)
    lbl_video.imgtk = imgtk          # se guarda una referencia para que Python no la borre de memoria
    lbl_video.configure(image=imgtk)

    ventana.after(15, actualizar_frame)


# --- Tarjetas de navegacion (sidebar) ---
crear_tarjeta_nav(sidebar, "📷", "1. Capturar\nRostros", iniciar_captura)
crear_tarjeta_nav(sidebar, "🧠", "2. Entrenar\nModelo", iniciar_entrenamiento)
crear_tarjeta_nav(sidebar, "🧑‍💻", "3. Reconocer\nRostro", iniciar_reconocimiento)

btn_detener = ctk.CTkButton(sidebar, text="⊖  DETENER", command=detener,
                             fg_color=COLOR_ROJO, hover_color=COLOR_ROJO_HOVER,
                             corner_radius=10, height=45, font=("Segoe UI", 13, "bold"))
btn_detener.pack(side="bottom", padx=20, pady=25, fill="x")

# --- Estado inicial ---
mostrar_placeholder()

ventana.mainloop()
