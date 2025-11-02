import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models, utils, callbacks
from tensorflow.keras.datasets import cifar10
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import load_model # Diperlukan untuk memuat model terbaik
from tensorflow.keras.preprocessing import image
from PIL import Image

# --- BAGIAN 1: SETUP & HIPERPARAMETER IMPROVISASI ---
print("--- Mempersiapkan Data dan Hyperparameter ---")

# Hyperparameters (IMPROVISASI: Menaikkan EPOCHS)
EPOCHS = 30 # <--- INI SUDAH DIUBAH MENJADI 30 EPOCH
BATCH_SIZE = 64
MODEL_PATH = "best_cifar10_improved.keras" # Nama file model terbaik
NUM_CLASSES = 10
IMG_SHAPE = (32, 32, 3)
CLASS_NAMES = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']

# Load data (CIFAR-10) 
(x_train, y_train), (x_test, y_test) = cifar10.load_data()
y_train = y_train.flatten()
y_test = y_test.flatten()

# Normalisasi & One-hot 
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
y_train_cat = utils.to_categorical(y_train, NUM_CLASSES)
y_test_cat = utils.to_categorical(y_test, NUM_CLASSES)


# --- BAGIAN 2: BUILD & TRAIN MODEL (IMPROVISASI CHECKPOINT) ---

# Build CNN Model (struktur sama dengan kode awal)
def build_model(input_shape=IMG_SHAPE, num_classes=NUM_CLASSES):
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

# Compile model 
model = build_model()
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Callback (IMPROVISASI: Tambah ModelCheckpoint)
cb = [
    callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True), # patience ditingkatkan
    callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True, # Hanya simpan model terbaik berdasarkan val_accuracy
        mode='max'
    )
]

# Train model 
print("\n--- Memulai Pelatihan Model (Maksimum 30 Epoch) ---")
history = model.fit(
    x_train, y_train_cat,
    validation_data=(x_test, y_test_cat),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=cb
)

print(f"\n Model terbaik disimpan ke {MODEL_PATH}")


# --- BAGIAN 3: EVALUASI & VISUALISASI HASIL (Tugas Galih) ---
print("\n--- Hasil Evaluasi & Visualisasi ---")

# Muat model terbaik (ModelCheckpoint memastikan model ini yang dimuat)
model_best = load_model(MODEL_PATH)
test_loss, test_acc = model_best.evaluate(x_test, y_test_cat, verbose=2)
print(f"\nTest Loss (Model Terbaik): {test_loss:.4f}")
print(f"Test Accuracy (Model Terbaik): {test_acc:.2%}")

# Confusion Matrix & Report
y_pred_probs = model_best.predict(x_test)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\nClassification Report (Model Terbaik):")
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

plt.figure(figsize=(8,6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix - CIFAR10 CNN')
plt.show()

# Training & Validation Plots (kode awal sudah bagus, hanya penyesuaian label)
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training & Validation Loss (Improvisasi)')

plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Training & Validation Accuracy (Improvisasi)')
plt.tight_layout()
plt.show()


# --- BAGIAN 4: FUNGSI INPUT GAMBAR BARU (Tugas Haykal) ---

def predict_new_image(model, class_names):
    print("\n--- Tugas Haykal: Memprediksi Gambar Baru ---")
    
    # Upload Gambar
    from google.colab import files
    uploaded = files.upload()
    image_filename = next(iter(uploaded))

    # Tampilkan Gambar Asli
    original_img = Image.open(image_filename)
    plt.figure(figsize=(4, 4))
    plt.imshow(original_img)
    plt.axis('off')
    plt.title(f"Gambar yang Diuji: {image_filename}")
    plt.show()

    # Pre-processing Gambar
    img = image.load_img(image_filename, target_size=(32, 32))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Prediksi
    predictions = model.predict(img_array)
    
    # Tampilkan Top 3 Probabilitas (Improvisasi Output)
    top_3_indices = np.argsort(predictions[0])[-3:][::-1]
    top_3_probs = predictions[0][top_3_indices] * 100
    top_3_names = [class_names[i] for i in top_3_indices]

    print("\n--- Hasil Klasifikasi Model Terbaik ---")
    print(f"Prediksi Utama: **{top_3_names[0]}**")
    print(f"Keyakinan: **{top_3_probs[0]:.2f}%**")

    plt.figure(figsize=(7, 4))
    plt.bar(top_3_names, top_3_probs, color=['#4CAF50', '#2196F3', '#FFC107'])
    plt.title('Top 3 Prediksi Kelas')
    plt.ylabel('Probabilitas (%)')
    plt.ylim(0, 100)
    plt.show()

# Jalankan fungsi prediksi gambar baru menggunakan model terbaik
predict_new_image(model_best, CLASS_NAMES)
