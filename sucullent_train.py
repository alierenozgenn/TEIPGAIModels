import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import seaborn as sns
import datetime
import json
import gc

# === 1. Ayarlar ===
BATCH_SIZE = 16  # CPU için uygun batch size
IMG_SIZE = (224, 224)
EPOCHS = 50
DATASET_DIR = "final_dataset"
MODEL_NAME = "suculent_model_second"
SAVE_DIR = "model_outputs_second"

# Bellek optimizasyonu
tf.config.experimental.set_memory_growth = True

# Çıktı dizinini oluştur
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

# === 2. Eğitim ve doğrulama veri setlerini yükle ===
print("🔄 Veri setleri yükleniyor...")

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "train"),
    label_mode="binary",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "val"),
    label_mode="binary",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

# Sınıf sayısı ve isimleri
class_names = train_ds.class_names
print(f"Sınıflar: {class_names}")

# === 3. Performans için önbellekleme ve veri normalizasyonu ===
def preprocess_data(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.map(preprocess_data, num_parallel_calls=AUTOTUNE).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.map(preprocess_data, num_parallel_calls=AUTOTUNE).prefetch(buffer_size=AUTOTUNE)

# Veri miktarını göster
train_images = tf.data.experimental.cardinality(train_ds).numpy() * BATCH_SIZE
val_images = tf.data.experimental.cardinality(val_ds).numpy() * BATCH_SIZE
print(f"Eğitim görüntüleri: ~{train_images}")
print(f"Doğrulama görüntüleri: ~{val_images}")

# === 4. Veri artırma (gelişmiş) ===
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2),
    layers.RandomTranslation(0.1, 0.1),
])

# === 5. Overfitting önlemek için stratejiler ===
regularizer = tf.keras.regularizers.l2(0.0001)

# === 6. Model mimarisi ===
# MobileNetV2 temel modeli
base_model = MobileNetV2(include_top=False, input_shape=(*IMG_SIZE, 3), weights='imagenet')
base_model.trainable = False  # İlk aşamada dondurulmuş

# Fonksiyonel API kullanarak model oluştur
inputs = tf.keras.Input(shape=(*IMG_SIZE, 3), name="input_layer")
x = data_augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D(name="global_pooling")(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(256, activation='relu', kernel_regularizer=regularizer, name="dense_1")(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(128, activation='relu', kernel_regularizer=regularizer, name="dense_2")(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation='sigmoid', name="output")(x)

model = tf.keras.Model(inputs, outputs, name="suculent_classifier_second")

# Modeli derle
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=[
        'accuracy', 
        tf.keras.metrics.AUC(name='auc'), 
        tf.keras.metrics.Precision(name='precision'), 
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.F1Score(name='f1_score')
    ]
)

# === 7. Modeli incele ===
model.summary()

# Model özetini dosyaya kaydet - basit yöntem
with open(os.path.join(SAVE_DIR, 'model_summary.txt'), 'w', encoding='utf-8') as f:
    # Modeli string olarak özetleyen bir fonksiyon
    stringlist = []
    model.summary(print_fn=lambda x: stringlist.append(x))
    model_summary = "\n".join(stringlist)
    f.write(model_summary)

# === 8. Callbacks ===
# Dosya adını .weights.h5 ile bitecek şekilde değiştir
checkpoint_path = os.path.join(SAVE_DIR, "best_model.weights.h5")
callbacks = [
    ModelCheckpoint(
        filepath=checkpoint_path,
        save_best_only=True, 
        save_weights_only=True,
        monitor="val_accuracy", 
        mode="max", 
        verbose=1
    ),
    EarlyStopping(
        monitor="val_accuracy", 
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss", 
        factor=0.2,
        patience=5,
        min_lr=1e-6, 
        verbose=1
    )
]

# === 9. Eğitim geçmişini depolamak için değişkenler ===
histories = []

# === 10. İlk Eğitim (base_model donmuş) ===
print("🔧 Aşama 1: Base model donmuş, sadece üst katmanlar eğitiliyor.")
history = model.fit(
    train_ds, 
    validation_data=val_ds, 
    epochs=15,
    callbacks=callbacks,
    verbose=1
)
histories.append(history)

# Eğitim metriklerini kaydet
with open(os.path.join(SAVE_DIR, 'stage1_history.json'), 'w', encoding='utf-8') as f:
    history_dict = history.history
    # NumPy dizilerini liste olarak dönüştür
    for key in history_dict:
        history_dict[key] = [float(x) for x in history_dict[key]]
    json.dump(history_dict, f)

# Belleği temizle
gc.collect()

# === 11. Fine-Tuning (Son katmanları açıyoruz) ===
print("🔧 Aşama 2: Fine-tuning başlıyor - son katmanları açıyoruz...")
# Base modelin son 50 katmanını eğitilebilir yap
for layer in base_model.layers[-50:]:
    layer.trainable = True

# Daha düşük öğrenme oranı ile yeniden derle
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=[
        'accuracy', 
        tf.keras.metrics.AUC(name='auc'), 
        tf.keras.metrics.Precision(name='precision'), 
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.F1Score(name='f1_score')
    ]
)

print(f"Eğitilebilir parametreler: {len(model.trainable_variables)}")
model.summary()

# Fine-tuning için checkpoint - dosya adını .weights.h5 ile bitecek şekilde değiştir
fine_tune_checkpoint = os.path.join(SAVE_DIR, "fine_tuned.weights.h5")
fine_tune_callbacks = [
    ModelCheckpoint(
        filepath=fine_tune_checkpoint,
        save_best_only=True, 
        save_weights_only=True,
        monitor="val_accuracy", 
        mode="max", 
        verbose=1
    ),
    EarlyStopping(
        monitor="val_accuracy", 
        patience=15,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss", 
        factor=0.1,
        patience=8,
        min_lr=1e-7, 
        verbose=1
    )
]

history_finetune = model.fit(
    train_ds, 
    validation_data=val_ds, 
    epochs=EPOCHS,
    initial_epoch=len(history.history['loss']),
    callbacks=fine_tune_callbacks,
    verbose=1
)
histories.append(history_finetune)

# Fine-tuning metriklerini kaydet
with open(os.path.join(SAVE_DIR, 'stage2_history.json'), 'w', encoding='utf-8') as f:
    history_dict = history_finetune.history
    # NumPy dizilerini liste olarak dönüştür
    for key in history_dict:
        history_dict[key] = [float(x) for x in history_dict[key]]
    json.dump(history_dict, f)

# Belleği temizle
gc.collect()

# === 12. Sonuçları değerlendir ===
# Test veri seti için değerlendirme
if os.path.exists(os.path.join(DATASET_DIR, "val")):
    print("🔍 Model değerlendiriliyor...")
    test_ds = val_ds  # Doğrulama setini test için kullan
    
    # Test sonuçlarını al
    test_results = model.evaluate(test_ds, verbose=1)
    print(f"Test sonuçları: {test_results}")
    
    # Tahminleri topla
    y_pred = []
    y_true = []
    
    for images, labels in test_ds:
        predictions = model.predict(images)
        y_pred.extend((predictions > 0.5).astype(int).flatten())
        y_true.extend(labels.numpy().flatten().astype(int))
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, 
                yticklabels=class_names)
    plt.xlabel('Tahmin Edilen')
    plt.ylabel('Gerçek')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(SAVE_DIR, 'confusion_matrix_second.png'))
    plt.close()
    
    # Sınıflandırma Raporu
    report = classification_report(y_true, y_pred, target_names=class_names)
    print("Sınıflandırma Raporu:")
    print(report)
    
    # Raporu dosyaya kaydet
    with open(os.path.join(SAVE_DIR, 'classification_report_second.txt'), 'w', encoding='utf-8') as f:
        f.write(report)
    
    # ROC Eğrisi
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(SAVE_DIR, 'roc_curve_second.png'))
    plt.close()

# === 13. Eğitim metriklerini görselleştir ===
# Tüm eğitim aşamalarını birleştir
combined_acc = []
combined_val_acc = []
combined_loss = []
combined_val_loss = []

for h in histories:
    combined_acc.extend(h.history['accuracy'])
    combined_val_acc.extend(h.history['val_accuracy'])
    combined_loss.extend(h.history['loss'])
    combined_val_loss.extend(h.history['val_loss'])

# Accuracy grafiği
plt.figure(figsize=(15, 6))
plt.subplot(1, 2, 1)
plt.plot(combined_acc, label='Eğitim Doğruluğu')
plt.plot(combined_val_acc, label='Doğrulama Doğruluğu')
plt.title('Model Doğruluğu')
plt.ylabel('Doğruluk')
plt.xlabel('Epoch')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='lower right')

# Loss grafiği
plt.subplot(1, 2, 2)
plt.plot(combined_loss, label='Eğitim Kaybı')
plt.plot(combined_val_loss, label='Doğrulama Kaybı')
plt.title('Model Kaybı')
plt.ylabel('Kayıp')
plt.xlabel('Epoch')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='upper right')
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, 'training_history_second.png'))
plt.close()

# Diğer metrikleri görselleştir
if 'auc' in histories[-1].history:
    plt.figure(figsize=(15, 10))
    
    # AUC
    plt.subplot(2, 2, 1)
    for i, h in enumerate(histories):
        if 'auc' in h.history:
            offset = 0 if i == 0 else len(histories[0].history['auc'])
            epochs = range(offset, offset + len(h.history['auc']))
            plt.plot(epochs, h.history['auc'], label=f'Eğitim AUC (Aşama {i+1})')
            plt.plot(epochs, h.history['val_auc'], label=f'Doğrulama AUC (Aşama {i+1})')
    plt.title('AUC')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    
    # Precision
    plt.subplot(2, 2, 2)
    for i, h in enumerate(histories):
        if 'precision' in h.history:
            offset = 0 if i == 0 else len(histories[0].history['precision'])
            epochs = range(offset, offset + len(h.history['precision']))
            plt.plot(epochs, h.history['precision'], label=f'Eğitim Precision (Aşama {i+1})')
            plt.plot(epochs, h.history['val_precision'], label=f'Doğrulama Precision (Aşama {i+1})')
    plt.title('Precision')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    
    # Recall
    plt.subplot(2, 2, 3)
    for i, h in enumerate(histories):
        if 'recall' in h.history:
            offset = 0 if i == 0 else len(histories[0].history['recall'])
            epochs = range(offset, offset + len(h.history['recall']))
            plt.plot(epochs, h.history['recall'], label=f'Eğitim Recall (Aşama {i+1})')
            plt.plot(epochs, h.history['val_recall'], label=f'Doğrulama Recall (Aşama {i+1})')
    plt.title('Recall')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    
    # F1 Score
    plt.subplot(2, 2, 4)
    for i, h in enumerate(histories):
        if 'f1_score' in h.history:
            offset = 0 if i == 0 else len(histories[0].history['f1_score'])
            epochs = range(offset, offset + len(h.history['f1_score']))
            plt.plot(epochs, h.history['f1_score'], label=f'Eğitim F1 (Aşama {i+1})')
            plt.plot(epochs, h.history['val_f1_score'], label=f'Doğrulama F1 (Aşama {i+1})')
    plt.title('F1 Score')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'additional_metrics_second.png'))
    plt.close()

# === 14. Modelin performansını test et ===
# Birkaç test görüntüsü üzerinde modeli görselle 
try:
    # Test veri setinden birkaç örnek al
    if os.path.exists(os.path.join(DATASET_DIR, "val")):
        test_samples = []
        test_labels = []
        
        for images, labels in test_ds.take(4):  # 4 batch al
            test_samples.extend(images.numpy())
            test_labels.extend(labels.numpy())
            
            if len(test_samples) >= 10:  # Maksimum 10 örnek
                break
        
        # İlk 10 örneği al
        test_samples = test_samples[:10]
        test_labels = test_labels[:10]
        
        # Tahminleri yap
        predictions = model.predict(np.array(test_samples))
        pred_labels = (predictions > 0.5).astype(int)
        
        # Görüntüle
        plt.figure(figsize=(15, 12))
        for i, (img, true_label, pred_label, confidence) in enumerate(zip(test_samples, test_labels, pred_labels, predictions)):
            plt.subplot(3, 4, i+1)
            plt.imshow(img)
            color = 'green' if true_label == pred_label else 'red'
            title = f"{class_names[int(true_label)]} - {int(confidence[0]*100)}% {class_names[int(pred_label[0])]}"
            plt.title(title, color=color)
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(SAVE_DIR, 'model_predictions_second.png'))
        plt.close()
except Exception as e:
    print(f"Örnek tahminleri görselleştirirken hata: {e}")

# === 15. Eğitilen modeli kaydet ===
# Farklı formatlarda kaydet
try:
    # 1. SavedModel formatında kaydet (TensorFlow Serving için)
    saved_model_path = os.path.join(SAVE_DIR, f"{MODEL_NAME}_saved_model")
    tf.saved_model.save(model, saved_model_path)
    print(f"✅ Model SavedModel formatında kaydedildi: {saved_model_path}")
    
    # 2. HDF5 formatında kaydet
    h5_path = os.path.join(SAVE_DIR, f"{MODEL_NAME}.h5")
    model.save(h5_path, save_format='h5')
    print(f"✅ Model HDF5 formatında kaydedildi: {h5_path}")
    
    # 3. Keras formatında kaydet (TF 2.6+ için)
    try:
        keras_path = os.path.join(SAVE_DIR, f"{MODEL_NAME}.keras")
        model.save(keras_path)
        print(f"✅ Model Keras formatında kaydedildi: {keras_path}")
    except:
        print("Keras formatında kaydetme başarısız oldu (TF sürümü eski olabilir)")
    
    # 4. Ağırlıkları ayrı kaydet - dosya adını .weights.h5 ile bitecek şekilde değiştir
    weights_path = os.path.join(SAVE_DIR, f"{MODEL_NAME}.weights.h5")
    model.save_weights(weights_path)
    print(f"✅ Model ağırlıkları kaydedildi: {weights_path}")
    
except Exception as e:
    print(f"Model kaydedilirken hata oluştu: {e}")
    # Hata durumunda alternatif kaydetme yöntemi
    print("🔧 Alternatif yöntem deneniyor...")
    try:
        # Sadece ağırlıkları kaydet - dosya adını .weights.h5 ile bitecek şekilde değiştir
        weights_path = os.path.join(SAVE_DIR, f"{MODEL_NAME}_weights_only.weights.h5")
        model.save_weights(weights_path)
        print(f"✅ Model ağırlıkları kaydedildi: {weights_path}")
    except Exception as e2:
        print(f"Alternatif kaydetme yöntemi de başarısız oldu: {e2}")

# === 16. Mobil uygulama için TFLite kaydet ===
try:
    # Normal TFLite modeli
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    
    tflite_path = os.path.join(SAVE_DIR, f"{MODEL_NAME}.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    
    # Dosya boyutunu kontrol et
    tflite_size = len(tflite_model) / (1024.0 * 1024.0)  # MB olarak
    print(f"TFLite model boyutu: {tflite_size:.2f} MB")
    
    # Optimize edilmiş TFLite modeli
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    optimized_tflite_model = converter.convert()
    
    optimized_tflite_path = os.path.join(SAVE_DIR, f"{MODEL_NAME}_optimized.tflite")
    with open(optimized_tflite_path, "wb") as f:
        f.write(optimized_tflite_model)
    
    # Dosya boyutunu kontrol et
    optimized_size = len(optimized_tflite_model) / (1024.0 * 1024.0)  # MB olarak
    print(f"Optimize edilmiş TFLite model boyutu: {optimized_size:.2f} MB")
    
    print(f"✅ Mobil için TFLite modeller kaydedildi: {tflite_path} ve {optimized_tflite_path}")
except Exception as e:
    print(f"TFLite dönüşümü sırasında hata: {e}")

# === 17. Eğitim ve değerlendirme özetini kaydet ===
try:
    with open(os.path.join(SAVE_DIR, 'model_summary_second.txt'), 'w', encoding='utf-8') as f:
        f.write("===== SUCULLENT MODEL ÖZET (İKİNCİ VERSİYON) =====\n")
        f.write(f"Eğitim veri seti boyutu: ~{train_images}\n")
        f.write(f"Doğrulama veri seti boyutu: ~{val_images}\n")
        f.write(f"Son doğrulama doğruluğu: {combined_val_acc[-1]:.4f}\n")
        f.write(f"Son doğrulama kaybı: {combined_val_loss[-1]:.4f}\n")
        
        if os.path.exists(os.path.join(DATASET_DIR, "val")):
            try:
                f.write(f"Test doğruluğu: {test_results[1]:.4f}\n")
                f.write("\n===== SINIFLANDIRMA RAPORU =====\n")
                f.write(report)
                f.write(f"\nROC AUC: {roc_auc:.4f}\n")
            except:
                f.write("Test sonuçları hesaplanamadı.\n")

    # Diğer metrikleri de kaydet
    if len(histories) > 0 and 'val_auc' in histories[-1].history:
        with open(os.path.join(SAVE_DIR, 'model_summary_second.txt'), 'a', encoding='utf-8') as f:
            f.write(f"\nSon AUC değeri: {histories[-1].history['val_auc'][-1]:.4f}\n")
            f.write(f"Son Precision: {histories[-1].history['val_precision'][-1]:.4f}\n")
            f.write(f"Son Recall: {histories[-1].history['val_recall'][-1]:.4f}\n")
            if 'val_f1_score' in histories[-1].history:
                f.write(f"Son F1 Score: {histories[-1].history['val_f1_score'][-1]:.4f}\n")

    # Tüm model dosyalarını listele
    with open(os.path.join(SAVE_DIR, 'model_summary_second.txt'), 'a', encoding='utf-8') as f:
        f.write("\n===== KAYDEDILEN MODEL DOSYALARI =====\n")
        for file in os.listdir(SAVE_DIR):
            if os.path.isfile(os.path.join(SAVE_DIR, file)):
                file_size = os.path.getsize(os.path.join(SAVE_DIR, file)) / (1024.0 * 1024.0)  # MB
                f.write(f"{file}: {file_size:.2f} MB\n")
except Exception as e:
    print(f"Özet dosyası oluşturulurken hata: {e}")

print("✅ Eğitim tamamlandı ve rapor oluşturuldu!")
print("📊 Model performans görselleri ve raporları oluşturuldu.")
print("📱 Mobil uygulama için TFLite model hazır.")
print(f"📁 Tüm çıktılar '{SAVE_DIR}' klasörüne kaydedildi.")