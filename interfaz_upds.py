import tkinter as tk
from tkinter import filedialog
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image, ImageTk


model = load_model('detector_upds.h5')

def cargar_y_analizar():
    ruta = filedialog.askopenfilename(filetypes=[("Imágenes", "*.jpg *.png *.jpeg")])
    if not ruta:
        return
    
    img = Image.open(ruta)
    img = img.resize((300, 300))
    foto = ImageTk.PhotoImage(img)
    label_imagen.config(image=foto)
    label_imagen.image = foto
    
    img_test = image.load_img(ruta, target_size=(224, 224))
    img_array = image.img_to_array(img_test)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    
    pred = model.predict(img_array, verbose=0)
    prob = float(pred[0][0])
    
    if prob > 0.5:
        resultado.config(text=f"✅ LOGO UPDS detectado\nConfianza: {prob:.2%}", fg="green")
    else:
        resultado.config(text=f"❌ NO es logo UPDS\nConfianza: {1-prob:.2%}", fg="red")


root = tk.Tk()
root.title("Detector UPDS")
root.geometry("500x500")

btn = tk.Button(root, text="Seleccionar imagen", command=cargar_y_analizar, font=("Arial", 14))
btn.pack(pady=20)

label_imagen = tk.Label(root)
label_imagen.pack(pady=20)

resultado = tk.Label(root, text="", font=("Arial", 16, "bold"))
resultado.pack(pady=20)

root.mainloop()
