import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import cv2
import os

IMG_SIZE = 224
BATCH_SIZE = 2
EPOCHS = 50  

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.3,
    zoom_range=0.3,
    horizontal_flip=True,
    fill_mode='nearest',
    brightness_range=[0.6, 1.4]
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    'dataset/train',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary', 
    shuffle=True
)

val_generator = val_datagen.flow_from_directory(
    'dataset/val',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

base_model = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  #

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')  
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print(" Entrenando con 5 imágenes...")
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    verbose=1
)

model.save('detector_upds.h5')
print("✅ Modelo guardado como 'detector_upds.h5'")

def detectar_logo_upds(ruta_imagen):
    """
    Devuelve True si encuentra el logo de la UPDS, False si no
    """
    img = tf.keras.preprocessing.image.load_img(ruta_imagen, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    
    prediccion = model.predict(img_array, verbose=0)
    probabilidad = float(prediccion[0][0])
    
    ES_UPDS = probabilidad > 0.5
    
    if ES_UPDS:
        print(f"✅ ¡ES LOGO DE LA UPDS! (Confianza: {probabilidad:.2%})")
    else:
        print(f"❌ NO es logo de la UPDS (Confianza: {1-probabilidad:.2%})")
    
    return ES_UPDS

if __name__ == "__main__":
    print("\n--- PRUEBA DEL DETECTOR ---")
    detectar_logo_upds("dataset/train/upds/images.jpg")