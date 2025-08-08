import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
import warnings
import random
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

print("🌱 BARIŞ ÇİÇEĞİ HASTALIK TESPİTİ - HATA DÜZELTİLDİ!")
print("=" * 60)
print("🎯 Hedef: %90+ Accuracy, 0.90+ F1-Score")
print("🔧 History birleştirme hatası düzeltildi!")
print("=" * 60)

# Seed ayarla
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)

# Temiz klasör yapısı
results_dir = "peace_lily_results_fixed"
if os.path.exists(results_dir):
    import shutil
    shutil.rmtree(results_dir)
    print("🗑️ Eski sonuçlar temizlendi")

os.makedirs(results_dir, exist_ok=True)
os.makedirs(f"{results_dir}/models", exist_ok=True)
os.makedirs(f"{results_dir}/plots", exist_ok=True)

# KÜÇÜK DATASET İÇİN OPTİMİZE PARAMETRELER
CONFIG = {
    'IMG_SIZE': 224,
    'BATCH_SIZE': 16,
    'EPOCHS': 100,
    'LEARNING_RATE': 0.001,
    'FINE_TUNE_LR': 0.0001,
    'PATIENCE': 20,  # Daha sabırlı
    'DROPOUT': 0.5,
    'L2_REG': 0.01
}

# Dataset yolları
DATASET_PATH = "dataset"
TRAIN_PATH = os.path.join(DATASET_PATH, "train")
VAL_PATH = os.path.join(DATASET_PATH, "val")
TEST_PATH = os.path.join(DATASET_PATH, "test")

def check_dataset():
    """Dataset varlığını kontrol et"""
    print("📂 Dataset Kontrolü...")
    
    paths = [TRAIN_PATH, VAL_PATH, TEST_PATH]
    classes = ['healthy', 'sick']
    
    total = 0
    for path_name, path in zip(['Train', 'Val', 'Test'], paths):
        if not os.path.exists(path):
            print(f"❌ {path} bulunamadı!")
            return False
        
        path_total = 0
        for class_name in classes:
            class_path = os.path.join(path, class_name)
            if os.path.exists(class_path):
                count = len([f for f in os.listdir(class_path) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                print(f"  {path_name}/{class_name}: {count}")
                path_total += count
                total += count
        
        print(f"  {path_name} Toplam: {path_total}")
    
    print(f"📊 Genel Toplam: {total} görsel")
    return True

def create_data_generators():
    """Agresif data augmentation ile veri jeneratörleri"""
    print("🔄 Agresif Data Augmentation Oluşturuluyor...")
    
    # Eğitim için çok agresif augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=40,
        width_shift_range=0.3,
        height_shift_range=0.3,
        shear_range=0.3,
        zoom_range=0.4,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.6, 1.4],
        channel_shift_range=0.3,
        fill_mode='nearest'
    )
    
    # Validation için hafif augmentation
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=10,
        horizontal_flip=True
    )
    
    # Test için sadece rescale
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Jeneratörler oluştur
    train_generator = train_datagen.flow_from_directory(
        TRAIN_PATH,
        target_size=(CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']),
        batch_size=CONFIG['BATCH_SIZE'],
        class_mode='binary',
        shuffle=True,
        seed=SEED
    )
    
    val_generator = val_datagen.flow_from_directory(
        VAL_PATH,
        target_size=(CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']),
        batch_size=CONFIG['BATCH_SIZE'],
        class_mode='binary',
        shuffle=False
    )
    
    test_generator = test_datagen.flow_from_directory(
        TEST_PATH,
        target_size=(CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']),
        batch_size=CONFIG['BATCH_SIZE'],
        class_mode='binary',
        shuffle=False
    )
    
    print(f"✅ Train: {train_generator.samples} görsel")
    print(f"✅ Val: {val_generator.samples} görsel")
    print(f"✅ Test: {test_generator.samples} görsel")
    print(f"✅ Sınıflar: {train_generator.class_indices}")
    
    return train_generator, val_generator, test_generator

def create_model():
    """MobileNetV2 tabanlı hafif model"""
    print("🏗️ MobileNetV2 Model Oluşturuluyor...")
    
    # Base model - mobil için optimize
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE'], 3),
        alpha=1.0  # Full model
    )
    
    # İlk eğitimde base model'i dondur
    base_model.trainable = False
    
    # Model mimarisi
    inputs = tf.keras.Input(shape=(CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE'], 3))
    x = base_model(inputs, training=False)
    
    # Global pooling
    x = layers.GlobalAveragePooling2D()(x)
    
    # Regularization
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(CONFIG['DROPOUT'])(x)
    
    # Classification head
    x = layers.Dense(512, activation='relu',
                    kernel_regularizer=tf.keras.regularizers.l2(CONFIG['L2_REG']))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(CONFIG['DROPOUT'] * 0.7)(x)
    
    x = layers.Dense(256, activation='relu',
                    kernel_regularizer=tf.keras.regularizers.l2(CONFIG['L2_REG']))(x)
    x = layers.Dropout(CONFIG['DROPOUT'] * 0.5)(x)
    
    # Output layer
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    model = tf.keras.Model(inputs, outputs)
    
    print("📋 Model Özeti:")
    print(f"   Toplam parametreler: {model.count_params():,}")
    
    return model, base_model

def train_model(model, base_model, train_gen, val_gen):
    """İki aşamalı eğitim - HATA DÜZELTİLDİ"""
    print("🚀 Model Eğitimi Başlıyor...")
    
    # Class weights hesapla
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(train_gen.classes),
        y=train_gen.classes
    )
    class_weight_dict = {i: class_weights[i] for i in range(len(class_weights))}
    print(f"⚖️ Sınıf ağırlıkları: {class_weight_dict}")
    
    # PHASE 1: Transfer Learning
    print("\n📚 PHASE 1: Transfer Learning (50 epoch)")
    model.compile(
        optimizer=Adam(learning_rate=CONFIG['LEARNING_RATE']),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks_phase1 = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=CONFIG['PATIENCE'],
            restore_best_weights=True,
            verbose=1,
            mode='max'
        ),
        ReduceLROnPlateau(
            monitor='val_accuracy',
            factor=0.5,
            patience=8,
            min_lr=1e-7,
            verbose=1,
            mode='max'
        ),
        ModelCheckpoint(
            f'{results_dir}/models/best_model_phase1.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
            mode='max'
        )
    ]
    
    history1 = model.fit(
        train_gen,
        epochs=50,
        validation_data=val_gen,
        callbacks=callbacks_phase1,
        class_weight=class_weight_dict,
        verbose=1
    )
    
    print(f"✅ Phase 1 tamamlandı - {len(history1.history['loss'])} epoch")
    
    # PHASE 2: Fine-tuning
    print("\n🔧 PHASE 2: Fine-tuning (50 epoch)")
    base_model.trainable = True
    
    # Sadece son katmanları fine-tune et
    for layer in base_model.layers[:-20]:
        layer.trainable = False
    
    # Düşük learning rate ile yeniden compile
    model.compile(
        optimizer=Adam(learning_rate=CONFIG['FINE_TUNE_LR']),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks_phase2 = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=CONFIG['PATIENCE'],
            restore_best_weights=True,
            verbose=1,
            mode='max'
        ),
        ReduceLROnPlateau(
            monitor='val_accuracy',
            factor=0.5,
            patience=8,
            min_lr=1e-8,
            verbose=1,
            mode='max'
        ),
        ModelCheckpoint(
            f'{results_dir}/models/best_model_final.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
            mode='max'
        )
    ]
    
    # Phase 2 başlangıç epoch'u
    initial_epoch = len(history1.history['loss'])
    
    history2 = model.fit(
        train_gen,
        epochs=CONFIG['EPOCHS'],  # Toplam epoch
        validation_data=val_gen,
        callbacks=callbacks_phase2,
        class_weight=class_weight_dict,
        verbose=1,
        initial_epoch=initial_epoch
    )
    
    print(f"✅ Phase 2 tamamlandı - {len(history2.history['loss'])} epoch")
    
    # GÜVENLI HISTORY BİRLEŞTİRME
    combined_history = {}
    
    # Phase 1 history'sini kopyala
    for key in history1.history.keys():
        combined_history[key] = history1.history[key].copy()
    
    # Phase 2 history'si varsa ekle
    if history2.history and len(history2.history.get('loss', [])) > 0:
        print("🔗 İki phase history'si birleştiriliyor...")
        for key in history2.history.keys():
            if key in combined_history:
                combined_history[key].extend(history2.history[key])
            else:
                combined_history[key] = history2.history[key].copy()
    else:
        print("⚠️ Phase 2 history boş - Sadece Phase 1 kullanılıyor")
    
    print(f"📊 Toplam epoch: {len(combined_history['loss'])}")
    
    return model, combined_history

def evaluate_model(model, test_gen, history):
    """Model değerlendirmesi"""
    print("📊 Model Değerlendirmesi...")
    
    # Test tahminleri
    test_gen.reset()
    predictions = model.predict(test_gen, verbose=0)
    y_pred_proba = predictions.flatten()
    y_pred = (y_pred_proba > 0.5).astype(int)
    y_true = test_gen.classes
    
    # Metrikler
    test_acc = accuracy_score(y_true, y_pred)
    test_precision = precision_score(y_true, y_pred, zero_division=0)
    test_recall = recall_score(y_true, y_pred, zero_division=0)
    test_f1 = f1_score(y_true, y_pred, zero_division=0)
    test_loss = model.evaluate(test_gen, verbose=0)[0]
    
    # Classification report
    class_names = ['Sağlıklı', 'Hasta']
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Sonuçları yazdır
    print(f"\n🎯 TEST SONUÇLARI:")
    print("=" * 40)
    print(f"🎯 Accuracy: {test_acc:.4f} ({test_acc*100:.1f}%)")
    print(f"🎯 Precision: {test_precision:.4f}")
    print(f"🎯 Recall: {test_recall:.4f}")
    print(f"🏆 F1-Score: {test_f1:.4f}")
    print(f"📉 Loss: {test_loss:.4f}")
    print("=" * 40)
    
    # Başarı değerlendirmesi
    if test_f1 >= 0.90 and test_acc >= 0.90:
        print("🏆 MÜKEMMEL! Hedef başarıldı!")
    elif test_f1 >= 0.80:
        print("✅ ÇOK İYİ! Kabul edilebilir performans")
    elif test_f1 >= 0.70:
        print("👍 İYİ! Geliştirilebilir")
    else:
        print("⚠️ DÜŞÜK! Daha fazla veri veya tuning gerekli")
    
    results = {
        'test_metrics': {
            'accuracy': float(test_acc),
            'precision': float(test_precision),
            'recall': float(test_recall),
            'f1_score': float(test_f1),
            'loss': float(test_loss)
        },
        'classification_report': report,
        'confusion_matrix': cm.tolist(),
        'training_history': history,
        'config': CONFIG,
        'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    return results, cm

def save_all_formats(model):
    """Tüm formatları kaydet"""
    print("💾 Model Formatları Kaydediliyor...")
    
    model_name = "peace_lily_disease_detector_fixed"
    
    # 1. H5 Format (Keras)
    try:
        h5_path = f"{results_dir}/models/{model_name}.h5"
        model.save(h5_path)
        print(f"  ✅ H5 Format: {h5_path}")
    except Exception as e:
        print(f"  ❌ H5 Error: {e}")
    
    # 2. SavedModel Format (TensorFlow)
    try:
        savedmodel_path = f"{results_dir}/models/{model_name}_savedmodel"
        model.save(savedmodel_path, save_format='tf')
        print(f"  ✅ SavedModel: {savedmodel_path}")
    except Exception as e:
        print(f"  ❌ SavedModel Error: {e}")
    
    # 3. TensorFlow Lite (Mobil)
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        
        tflite_path = f"{results_dir}/models/{model_name}.tflite"
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        print(f"  ✅ TFLite: {tflite_path}")
        
        # Quantized TFLite (Daha küçük)
        converter_q = tf.lite.TFLiteConverter.from_keras_model(model)
        converter_q.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_q_model = converter_q.convert()
        
        tflite_q_path = f"{results_dir}/models/{model_name}_quantized.tflite"
        with open(tflite_q_path, 'wb') as f:
            f.write(tflite_q_model)
        print(f"  ✅ TFLite Quantized: {tflite_q_path}")
        
    except Exception as e:
        print(f"  ❌ TFLite Error: {e}")

def create_visualizations(history, cm, results):
    """Görselleştirmeler oluştur"""
    print("📈 Görselleştirmeler Oluşturuluyor...")
    
    # Ana grafik
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('BARIŞ ÇİÇEĞİ HASTALIK TESPİTİ - DÜZELTİLMİŞ SONUÇLAR', 
                fontsize=16, fontweight='bold')
    
    epochs = range(1, len(history['loss']) + 1)
    
    # Loss grafiği
    axes[0, 0].plot(epochs, history['loss'], 'b-', label='Training Loss', linewidth=2)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    axes[0, 0].set_title('Model Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Fine-tuning başlangıcını göster (eğer varsa)
    if len(epochs) > 50:
        axes[0, 0].axvline(x=50, color='green', linestyle='--', alpha=0.7, label='Fine-tuning')
    
    # Accuracy grafiği
    axes[0, 1].plot(epochs, history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
    axes[0, 1].plot(epochs, history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
    axes[0, 1].set_title('Model Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    if len(epochs) > 50:
        axes[0, 1].axvline(x=50, color='green', linestyle='--', alpha=0.7)
    
    # Confusion Matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Sağlıklı', 'Hasta'], 
                yticklabels=['Sağlıklı', 'Hasta'], ax=axes[0, 2])
    axes[0, 2].set_title('Confusion Matrix')
    axes[0, 2].set_xlabel('Tahmin')
    axes[0, 2].set_ylabel('Gerçek')
    
    # Metrik karşılaştırması
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    values = [results['test_metrics'][m] for m in metrics]
    colors = ['green' if v > 0.85 else 'orange' if v > 0.70 else 'red' for v in values]
    
    bars = axes[1, 0].bar(metrics, values, color=colors, alpha=0.7)
    axes[1, 0].set_title('Test Metrikleri')
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].set_ylabel('Değer')
    
    # Değerleri bar üzerine yaz
    for bar, value in zip(bars, values):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Learning rate schedule
    if len(epochs) > 50:
        lr_phase1 = [CONFIG['LEARNING_RATE']] * 50
        lr_phase2 = [CONFIG['FINE_TUNE_LR']] * (len(epochs) - 50)
        lr_schedule = lr_phase1 + lr_phase2
    else:
        lr_schedule = [CONFIG['LEARNING_RATE']] * len(epochs)
    
    axes[1, 1].plot(epochs, lr_schedule, 'g-', linewidth=2)
    axes[1, 1].set_title('Learning Rate Schedule')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].set_yscale('log')
    axes[1, 1].grid(True, alpha=0.3)
    
    if len(epochs) > 50:
        axes[1, 1].axvline(x=50, color='red', linestyle='--', alpha=0.7)
    
    # Özet bilgiler
    axes[1, 2].axis('off')
    summary_text = f"""
MODEL ÖZETİ (DÜZELTİLMİŞ)

🎯 Accuracy: {results['test_metrics']['accuracy']:.3f}
🎯 F1-Score: {results['test_metrics']['f1_score']:.3f}
🎯 Precision: {results['test_metrics']['precision']:.3f}
🎯 Recall: {results['test_metrics']['recall']:.3f}

📱 Model: MobileNetV2
⚙️ Epochs: {len(epochs)}
📊 Batch Size: {CONFIG['BATCH_SIZE']}
🧠 Parameters: {results.get('total_params', 'N/A')}

🔧 HATA DÜZELTİLDİ!
{'🏆 BAŞARILI' if results['test_metrics']['f1_score'] > 0.85 else '⚠️ GELİŞTİRİLEBİLİR'}
    """
    
    axes[1, 2].text(0.1, 0.5, summary_text, fontsize=10, 
                    verticalalignment='center', fontfamily='monospace',
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgreen", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(f'{results_dir}/plots/training_results_fixed.png', 
               dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✅ Görselleştirmeler kaydedildi")

def main():
    """Ana eğitim fonksiyonu"""
    start_time = datetime.now()
    
    print("🌱 BARIŞ ÇİÇEĞİ HASTALIK TESPİTİ EĞİTİMİ - DÜZELTİLDİ")
    print("=" * 60)
    
    # GPU kontrolü
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"🖥️ GPU: {len(gpus)} cihaz aktif")
        except RuntimeError as e:
            print(f"⚠️ GPU ayar uyarısı: {e}")
    else:
        print("🖥️ CPU modunda çalışıyor")
    
    print(f"🧠 TensorFlow: {tf.__version__}")
    
    # Dataset kontrolü
    if not check_dataset():
        print("❌ Dataset bulunamadı! Lütfen dataset klasörünü kontrol edin.")
        return None
    
    # Veri jeneratörleri
    train_gen, val_gen, test_gen = create_data_generators()
    
    # Model oluştur
    model, base_model = create_model()
    
    # Eğitim
    print(f"\n⏰ Eğitim başlangıç: {start_time.strftime('%H:%M:%S')}")
    model, history = train_model(model, base_model, train_gen, val_gen)
    
    # Değerlendirme
    results, cm = evaluate_model(model, test_gen, history)
    
    # Model parametrelerini ekle
    results['total_params'] = model.count_params()
    results['trainable_params'] = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    
    # Görselleştirmeler
    create_visualizations(history, cm, results)
    
    # Tüm formatları kaydet
    save_all_formats(model)
    
    # Sonuçları JSON olarak kaydet
    with open(f'{results_dir}/final_results_fixed.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    
    # Eğitim süresi
    end_time = datetime.now()
    duration = end_time - start_time
    
    # Final özet
    print("\n" + "=" * 60)
    print("🎉 DÜZELTİLMİŞ EĞİTİM TAMAMLANDI!")
    print("=" * 60)
    print(f"⏰ Süre: {duration}")
    print(f"🏆 Final F1-Score: {results['test_metrics']['f1_score']:.4f}")
    print(f"🎯 Final Accuracy: {results['test_metrics']['accuracy']:.4f}")
    print(f"📁 Sonuçlar: {results_dir}/")
    print("\n📋 DOSYALAR:")
    print(f"   🤖 Modeller: {results_dir}/models/")
    print(f"   📊 Grafikler: {results_dir}/plots/")
    print(f"   📄 Sonuçlar: {results_dir}/final_results_fixed.json")
    print("=" * 60)
    
    return results

if __name__ == "__main__":
    # Düzeltilmiş eğitimi başlat
    results = main()
    
    if results:
        print("\n✅ Tüm işlemler başarıyla tamamlandı!")
        print("🔧 History birleştirme hatası düzeltildi!")
        print("📱 Mobil uyumlu tüm formatlar hazır!")
    else:
        print("\n❌ Eğitim tamamlanamadı!")
