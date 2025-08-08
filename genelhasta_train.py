import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')

# GPU ayarları
physical_devices = tf.config.experimental.list_physical_devices('GPU')
if len(physical_devices) > 0:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)
    print("GPU kullanılıyor")
else:
    print("CPU kullanılıyor")

# Sabitler
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001

# Output klasörü oluştur
os.makedirs('output', exist_ok=True)
os.makedirs('output/models', exist_ok=True)
os.makedirs('output/plots', exist_ok=True)

print("🌱 Ev Bitkisi Hastalık Tespiti Modeli Eğitimi Başlıyor...")
print("=" * 60)

# Dataset analizi
def analyze_dataset():
    print("📊 Dataset Analizi Yapılıyor...")
    
    dataset_info = {
        'Split': ['Train', 'Validation', 'Test'],
        'Healthy': [],
        'Sick': [],
        'Total': []
    }
    
    for split in ['train', 'val', 'test']:
        healthy_path = f'dataset/{split}/healthy'
        sick_path = f'dataset/{split}/sick'
        
        healthy_count = len([f for f in os.listdir(healthy_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        sick_count = len([f for f in os.listdir(sick_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        dataset_info['Healthy'].append(healthy_count)
        dataset_info['Sick'].append(sick_count)
        dataset_info['Total'].append(healthy_count + sick_count)
    
    df = pd.DataFrame(dataset_info)
    print(df)
    
    # Dataset dağılım grafiği
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Bar plot - Split bazında dağılım
    x = np.arange(len(df['Split']))
    width = 0.35
    
    axes[0,0].bar(x - width/2, df['Healthy'], width, label='Healthy', color='#2ecc71', alpha=0.8)
    axes[0,0].bar(x + width/2, df['Sick'], width, label='Sick', color='#e74c3c', alpha=0.8)
    axes[0,0].set_xlabel('Dataset Split')
    axes[0,0].set_ylabel('Görsel Sayısı')
    axes[0,0].set_title('Dataset Dağılımı - Split Bazında')
    axes[0,0].set_xticks(x)
    axes[0,0].set_xticklabels(df['Split'])
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # Pie chart - Toplam dağılım
    total_healthy = sum(df['Healthy'])
    total_sick = sum(df['Sick'])
    
    axes[0,1].pie([total_healthy, total_sick], 
                  labels=['Healthy', 'Sick'], 
                  colors=['#2ecc71', '#e74c3c'],
                  autopct='%1.1f%%',
                  startangle=90)
    axes[0,1].set_title('Toplam Dataset Dağılımı')
    
    # Stacked bar chart
    axes[1,0].bar(df['Split'], df['Healthy'], label='Healthy', color='#2ecc71', alpha=0.8)
    axes[1,0].bar(df['Split'], df['Sick'], bottom=df['Healthy'], label='Sick', color='#e74c3c', alpha=0.8)
    axes[1,0].set_xlabel('Dataset Split')
    axes[1,0].set_ylabel('Görsel Sayısı')
    axes[1,0].set_title('Dataset Dağılımı - Yığılmış')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # Percentage chart
    percentages = []
    for i in range(len(df)):
        healthy_pct = (df['Healthy'][i] / df['Total'][i]) * 100
        sick_pct = (df['Sick'][i] / df['Total'][i]) * 100
        percentages.append([healthy_pct, sick_pct])
    
    percentages = np.array(percentages)
    
    axes[1,1].bar(df['Split'], percentages[:, 0], label='Healthy %', color='#2ecc71', alpha=0.8)
    axes[1,1].bar(df['Split'], percentages[:, 1], bottom=percentages[:, 0], label='Sick %', color='#e74c3c', alpha=0.8)
    axes[1,1].set_xlabel('Dataset Split')
    axes[1,1].set_ylabel('Yüzde (%)')
    axes[1,1].set_title('Dataset Dağılımı - Yüzdelik')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('output/plots/dataset_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return df

# Data Augmentation - Ev bitkileri için özel
def create_data_generators():
    print("🔄 Data Augmentation Hazırlanıyor...")
    
    # Ev bitkileri için özel augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=25,           # Ev bitkilerinde doğal açı değişimleri
        width_shift_range=0.15,      # Saksı pozisyon değişimleri
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.2,              # Yakın/uzak çekim simülasyonu
        horizontal_flip=True,        # Yaprak simetrisi
        brightness_range=[0.7, 1.3], # Ev ışığı değişimleri
        channel_shift_range=0.1,     # Renk ton değişimleri
        fill_mode='nearest'
    )
    
    # Validation ve test için sadece rescale
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Data generators
    train_generator = train_datagen.flow_from_directory(
        'dataset/train',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=True,
        seed=42
    )
    
    val_generator = val_test_datagen.flow_from_directory(
        'dataset/val',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )
    
    test_generator = val_test_datagen.flow_from_directory(
        'dataset/test',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )
    
    return train_generator, val_generator, test_generator

# Model oluşturma - EfficientNetB3 (en iyi performans için)
def create_model():
    print("🏗️ Model Oluşturuluyor (EfficientNetB3 + Transfer Learning)...")
    
    # Base model
    base_model = EfficientNetB3(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # İlk katmanları dondur
    base_model.trainable = False
    
    # Custom head
    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')
    ])
    
    return model, base_model

# Class weights hesaplama
def calculate_class_weights(train_generator):
    print("⚖️ Class Weights Hesaplanıyor...")
    
    # Class counts
    class_counts = np.bincount(train_generator.classes)
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(train_generator.classes),
        y=train_generator.classes
    )
    
    class_weight_dict = dict(enumerate(class_weights))
    print(f"Class weights: {class_weight_dict}")
    
    return class_weight_dict

# Callbacks
def create_callbacks():
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=8,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            'output/models/best_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    return callbacks

# Model değerlendirme ve görselleştirme
def evaluate_and_visualize(model, test_generator, history):
    print("📈 Model Değerlendiriliyor ve Sonuçlar Görselleştiriliyor...")
    
    # Test predictions
    test_generator.reset()
    predictions = model.predict(test_generator, verbose=1)
    y_pred = (predictions > 0.5).astype(int).flatten()
    y_true = test_generator.classes
    
    # Classification report
    report = classification_report(y_true, y_pred, target_names=['Healthy', 'Sick'], output_dict=True)
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, predictions)
    roc_auc = auc(fpr, tpr)
    
    # Görselleştirme
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    
    # Training History - Loss
    axes[0,0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[0,0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0,0].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[0,0].set_xlabel('Epoch')
    axes[0,0].set_ylabel('Loss')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # Training History - Accuracy
    axes[0,1].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    axes[0,1].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[0,1].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0,1].set_xlabel('Epoch')
    axes[0,1].set_ylabel('Accuracy')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # Learning Rate
    if 'lr' in history.history:
        axes[0,2].plot(history.history['lr'], linewidth=2, color='orange')
        axes[0,2].set_title('Learning Rate', fontsize=14, fontweight='bold')
        axes[0,2].set_xlabel('Epoch')
        axes[0,2].set_ylabel('Learning Rate')
        axes[0,2].set_yscale('log')
        axes[0,2].grid(True, alpha=0.3)
    
    # Confusion Matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Healthy', 'Sick'],
                yticklabels=['Healthy', 'Sick'],
                ax=axes[1,0])
    axes[1,0].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    axes[1,0].set_xlabel('Predicted')
    axes[1,0].set_ylabel('Actual')
    
    # ROC Curve
    axes[1,1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    axes[1,1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[1,1].set_xlim([0.0, 1.0])
    axes[1,1].set_ylim([0.0, 1.05])
    axes[1,1].set_xlabel('False Positive Rate')
    axes[1,1].set_ylabel('True Positive Rate')
    axes[1,1].set_title('ROC Curve', fontsize=14, fontweight='bold')
    axes[1,1].legend(loc="lower right")
    axes[1,1].grid(True, alpha=0.3)
    
    # Metrics Bar Chart
    metrics = ['Precision', 'Recall', 'F1-Score']
    healthy_scores = [report['Healthy']['precision'], report['Healthy']['recall'], report['Healthy']['f1-score']]
    sick_scores = [report['Sick']['precision'], report['Sick']['recall'], report['Sick']['f1-score']]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    axes[1,2].bar(x - width/2, healthy_scores, width, label='Healthy', color='#2ecc71', alpha=0.8)
    axes[1,2].bar(x + width/2, sick_scores, width, label='Sick', color='#e74c3c', alpha=0.8)
    axes[1,2].set_xlabel('Metrics')
    axes[1,2].set_ylabel('Score')
    axes[1,2].set_title('Classification Metrics', fontsize=14, fontweight='bold')
    axes[1,2].set_xticks(x)
    axes[1,2].set_xticklabels(metrics)
    axes[1,2].legend()
    axes[1,2].grid(True, alpha=0.3)
    axes[1,2].set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig('output/plots/training_results.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Detaylı sonuçları kaydet
    results = {
        'Test Accuracy': report['accuracy'],
        'Test Loss': model.evaluate(test_generator, verbose=0)[0],
        'ROC AUC': roc_auc,
        'Healthy Precision': report['Healthy']['precision'],
        'Healthy Recall': report['Healthy']['recall'],
        'Healthy F1-Score': report['Healthy']['f1-score'],
        'Sick Precision': report['Sick']['precision'],
        'Sick Recall': report['Sick']['recall'],
        'Sick F1-Score': report['Sick']['f1-score'],
        'Best Val Accuracy': max(history.history['val_accuracy']),
        'Best Val Loss': min(history.history['val_loss'])
    }
    
    # Sonuçları dosyaya kaydet
    with open('output/detailed_results.txt', 'w') as f:
        f.write("🌱 EV BİTKİSİ HASTALIK TESPİTİ MODELİ SONUÇLARI\n")
        f.write("=" * 50 + "\n\n")
        
        for key, value in results.items():
            f.write(f"{key}: {value:.4f}\n")
        
        f.write("\n" + "=" * 50 + "\n")
        f.write("DETAYLI CLASSIFICATION REPORT:\n\n")
        f.write(classification_report(y_true, y_pred, target_names=['Healthy', 'Sick']))
    
    return results

# Model kaydetme (tüm formatlar)
def save_models(model):
    print("💾 Model Tüm Formatlarda Kaydediliyor...")
    
    # Keras H5 format
    model.save('output/models/plant_disease_model.h5')
    print("✅ H5 format kaydedildi")
    
    # SavedModel format
    model.save('output/models/plant_disease_savedmodel')
    print("✅ SavedModel format kaydedildi")
    
    # TensorFlow Lite format (mobil için)
    converter = tf.lite.TFLiteConverter.from_saved_model('output/models/plant_disease_savedmodel')
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    
    with open('output/models/plant_disease_model.tflite', 'wb') as f:
        f.write(tflite_model)
    print("✅ TFLite format kaydedildi (mobil için)")
    
    # Quantized TFLite (daha küçük boyut)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = None
    tflite_quantized_model = converter.convert()
    
    with open('output/models/plant_disease_model_quantized.tflite', 'wb') as f:
        f.write(tflite_quantized_model)
    print("✅ Quantized TFLite format kaydedildi")

# Ana eğitim fonksiyonu
def main():
    print("🚀 Eğitim Başlıyor...")
    
    # Dataset analizi
    dataset_df = analyze_dataset()
    
    # Data generators
    train_gen, val_gen, test_gen = create_data_generators()
    
    # Model oluştur
    model, base_model = create_model()
    
    # Class weights
    class_weights = calculate_class_weights(train_gen)
    
    # Model compile
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    print("📋 Model Özeti:")
    model.summary()
    
    # Callbacks
    callbacks = create_callbacks()
    
    print("🎯 1. Aşama: Transfer Learning Eğitimi Başlıyor...")
    
    # İlk eğitim (frozen base model)
    history1 = model.fit(
        train_gen,
        epochs=30,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )
    
    print("🔓 2. Aşama: Fine-tuning Başlıyor...")
    
    # Base model'in son katmanlarını aç
    base_model.trainable = True
    
    # Son 50 katmanı eğitilebilir yap
    for layer in base_model.layers[:-50]:
        layer.trainable = False
    
    # Düşük learning rate ile yeniden compile
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE/10),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Fine-tuning
    history2 = model.fit(
        train_gen,
        epochs=EPOCHS-30,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
        initial_epoch=30
    )
    
    # History'leri birleştir
    combined_history = keras.utils.History()
    for key in history1.history.keys():
        combined_history.history[key] = history1.history[key] + history2.history[key]
    
    print("📊 Model Değerlendiriliyor...")
    
    # En iyi modeli yükle
    model.load_weights('output/models/best_model.h5')
    
    # Değerlendirme ve görselleştirme
    results = evaluate_and_visualize(model, test_gen, combined_history)
    
    # Modelleri kaydet
    save_models(model)
    
    print("\n" + "🎉" * 20)
    print("EĞİTİM TAMAMLANDI!")
    print("🎉" * 20)
    print(f"\n📈 SONUÇLAR:")
    print(f"Test Accuracy: {results['Test Accuracy']:.4f}")
    print(f"ROC AUC: {results['ROC AUC']:.4f}")
    print(f"Best Val Accuracy: {results['Best Val Accuracy']:.4f}")
    print(f"\n📁 Tüm sonuçlar 'output' klasöründe kaydedildi!")
    print(f"📱 Mobil modeller (TFLite) hazır!")

if __name__ == "__main__":
    main()