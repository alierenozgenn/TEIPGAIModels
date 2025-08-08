# Gerekli kütüphaneleri içe aktaralım
import os
import time
import json
import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')  # GUI pencerelerini engelle
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard, CSVLogger
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import seaborn as sns
import pandas as pd
import gc

# TensorFlow bilgilerini göster
print(f"TensorFlow Versiyonu: {tf.__version__}")
print(f"Kullanılabilir GPU'lar: {tf.config.list_physical_devices('GPU')}")

# Bellek temizleme fonksiyonu
def clear_memory():
    """TensorFlow oturumunu temizler ve belleği boşaltır."""
    tf.keras.backend.clear_session()
    gc.collect()
    print("Bellek temizlendi.")

# Eğitim parametreleri
IMG_SIZE = 224  # ResNet50 için standart boyut
BATCH_SIZE = 8  # CPU için küçük batch size
INITIAL_LEARNING_RATE = 0.0001
EPOCHS = 50  # Early stopping kullanacağız
FINE_TUNING_EPOCHS = 20
FINE_TUNING_LAYERS = 30  # ResNet50'nin son 30 katmanını fine-tune edeceğiz

# Veri seti ve çıktı yolları - kendi yolunuza göre ayarlayın
DATASET_PATH = './dataset_split'  # VS Code'da çalışırken bu klasörün proje dizininde olduğunu varsayıyoruz
OUTPUT_PATH = './aloe_vera_model_output'  # Çıktılar için klasör

# Çıktı klasörünü oluştur
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Eğitim zamanını kaydetmek için
start_time = time.time()

# Veri seti yollarını kontrol et
def check_paths():
    """Veri seti yollarını kontrol eder."""
    # Veri seti yolunu kontrol et
    if not os.path.exists(DATASET_PATH):
        print(f"Veri seti yolu bulunamadı: {DATASET_PATH}")
        return False
    
    # Alt klasörleri kontrol et
    for split in ['train', 'val', 'test']:
        split_path = os.path.join(DATASET_PATH, split)
        if not os.path.exists(split_path):
            print(f"'{split}' klasörü bulunamadı: {split_path}")
            return False
        
        for class_name in ['healthy', 'sick']:
            class_path = os.path.join(split_path, class_name)
            if not os.path.exists(class_path):
                print(f"'{class_name}' klasörü bulunamadı: {class_path}")
                return False
            
            # Görüntü sayısını kontrol et
            images = [f for f in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, f))]
            if len(images) == 0:
                print(f"'{class_path}' klasöründe görüntü bulunamadı!")
                return False
            
    print("Tüm yollar ve veri seti kontrol edildi. Her şey hazır!")
    return True

# Eğitim durumunu kaydet ve yükle
def save_training_state(epoch, history=None, fine_tuning=False):
    """Eğitim durumunu kaydeder."""
    state = {
        'epoch': epoch,
        'fine_tuning': fine_tuning,
        'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    if history:
        # Son epoch'un metriklerini kaydet
        for key in history.history:
            state[key] = float(history.history[key][-1])
    
    state_path = os.path.join(OUTPUT_PATH, 'training_state.json')
    with open(state_path, 'w') as f:
        json.dump(state, f)
    
    print(f"Eğitim durumu kaydedildi: {state_path}")

def load_training_state():
    """Kaydedilmiş eğitim durumunu yükler."""
    state_path = os.path.join(OUTPUT_PATH, 'training_state.json')
    if os.path.exists(state_path):
        with open(state_path, 'r') as f:
            state = json.load(f)
        print(f"Eğitim durumu yüklendi: {state}")
        return state
    return None

# Veri seti istatistiklerini göster
def show_dataset_stats():
    """Veri seti istatistiklerini gösterir."""
    train_healthy = len([f for f in os.listdir(os.path.join(DATASET_PATH, 'train', 'healthy')) if os.path.isfile(os.path.join(DATASET_PATH, 'train', 'healthy', f))])
    train_sick = len([f for f in os.listdir(os.path.join(DATASET_PATH, 'train', 'sick')) if os.path.isfile(os.path.join(DATASET_PATH, 'train', 'sick', f))])
    val_healthy = len([f for f in os.listdir(os.path.join(DATASET_PATH, 'val', 'healthy')) if os.path.isfile(os.path.join(DATASET_PATH, 'val', 'healthy', f))])
    val_sick = len([f for f in os.listdir(os.path.join(DATASET_PATH, 'val', 'sick')) if os.path.isfile(os.path.join(DATASET_PATH, 'val', 'sick', f))])
    test_healthy = len([f for f in os.listdir(os.path.join(DATASET_PATH, 'test', 'healthy')) if os.path.isfile(os.path.join(DATASET_PATH, 'test', 'healthy', f))])
    test_sick = len([f for f in os.listdir(os.path.join(DATASET_PATH, 'test', 'sick')) if os.path.isfile(os.path.join(DATASET_PATH, 'test', 'sick', f))])

    print("\nVeri seti istatistikleri:")
    print(f"Eğitim seti: {train_healthy} sağlıklı, {train_sick} hasta görüntü (Toplam: {train_healthy + train_sick})")
    print(f"Doğrulama seti: {val_healthy} sağlıklı, {val_sick} hasta görüntü (Toplam: {val_healthy + val_sick})")
    print(f"Test seti: {test_healthy} sağlıklı, {test_sick} hasta görüntü (Toplam: {test_healthy + test_sick})")
    print(f"Toplam: {train_healthy + train_sick + val_healthy + val_sick + test_healthy + test_sick} görüntü")
    
    # Veri seti dağılımını görselleştir
    plt.figure(figsize=(12, 5))
    
    # Veri seti dağılımı
    plt.subplot(1, 2, 1)
    data = {
        'Eğitim': [train_healthy, train_sick],
        'Doğrulama': [val_healthy, val_sick],
        'Test': [test_healthy, test_sick]
    }
    df = pd.DataFrame(data, index=['Sağlıklı', 'Hasta'])
    df.plot(kind='bar', ax=plt.gca())
    plt.title('Veri Seti Dağılımı')
    plt.ylabel('Görüntü Sayısı')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Sınıf dağılımı
    plt.subplot(1, 2, 2)
    total_healthy = train_healthy + val_healthy + test_healthy
    total_sick = train_sick + val_sick + test_sick
    plt.pie([total_healthy, total_sick], labels=['Sağlıklı', 'Hasta'], autopct='%1.1f%%', colors=['#4CAF50', '#F44336'])
    plt.title('Sınıf Dağılımı')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, 'dataset_distribution.png'))
    # plt.show() satırı kaldırıldı
    
    return {
        'train_healthy': train_healthy,
        'train_sick': train_sick,
        'val_healthy': val_healthy,
        'val_sick': val_sick,
        'test_healthy': test_healthy,
        'test_sick': test_sick
    }

# Veri jeneratörlerini oluştur
def create_data_generators():
    """Veri jeneratörlerini oluşturur."""
    # Veri artırma (augmentation) - veri setiniz zaten augmented olduğu için minimal
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,  # Rotasyon
        zoom_range=0.15,    # Zoom
        width_shift_range=0.1,  # Yatay kaydırma
        height_shift_range=0.1,  # Dikey kaydırma
        horizontal_flip=True,
        vertical_flip=True,  # Dikey çevirme
        brightness_range=[0.8, 1.2],  # Parlaklık değişimi
        fill_mode='nearest'
    )

    # Validation ve test için sadece rescaling
    val_test_datagen = ImageDataGenerator(rescale=1./255)

    # Eğitim veri yükleyicisi
    train_generator = train_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'train'),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=True
    )

    # Doğrulama veri yükleyicisi
    validation_generator = val_test_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'val'),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )

    # Test veri yükleyicisi
    test_generator = val_test_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'test'),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )

    # Sınıf etiketlerini alalım
    class_indices = train_generator.class_indices
    print("\nSınıf etiketleri:", class_indices)
    class_names = list(class_indices.keys())

    # Adım sayılarını doğru hesaplayalım (yukarı yuvarlama)
    steps_per_epoch = np.ceil(train_generator.samples / BATCH_SIZE).astype(int)
    validation_steps = np.ceil(validation_generator.samples / BATCH_SIZE).astype(int)
    test_steps = np.ceil(test_generator.samples / BATCH_SIZE).astype(int)

    print(f"\nEğitim adımları: {steps_per_epoch} adım/epoch")
    print(f"Doğrulama adımları: {validation_steps} adım/epoch")
    print(f"Test adımları: {test_steps} adım/epoch")
    
    # Örnek görüntüleri gösterme kısmı atlandı
    
    return train_generator, validation_generator, test_generator, class_names, steps_per_epoch, validation_steps, test_steps

# Model oluşturma fonksiyonu
def create_model():
    """ResNet50 tabanlı bir model oluşturur ve döndürür."""
    # Transfer learning için ResNet50 modelini yükleyelim
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # Temel modeli donduralım (eğitim sırasında ağırlıkları güncellenmeyecek)
    base_model.trainable = False
    
    # Modelimizi oluşturalım - Gelişmiş sınıflandırıcı
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    x = Dense(512, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    predictions = Dense(1, activation='sigmoid')(x)  # Binary sınıflandırma için sigmoid
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Model özeti
    model.summary()
    
    # Model mimarisini görselleştirme atlandı
    print("Model mimarisi görselleştirme atlandı.")
    
    return model, base_model

# Callback'leri oluştur
def create_callbacks():
    """Eğitim sırasında kullanılacak callback'leri oluşturur."""
    # Eğitim sonuçlarını kaydetmek için log dizini
    log_dir = os.path.join(OUTPUT_PATH, "logs", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(log_dir, exist_ok=True)
    
    # Model checkpoint
    checkpoint = ModelCheckpoint(
        os.path.join(OUTPUT_PATH, 'aloe_vera_model_best.h5'),
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    # Early stopping
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1,
        min_delta=0.001
    )
    
    # Reduce learning rate
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=5,
        min_lr=1e-6,
        verbose=1
    )
    
    # TensorBoard
    tensorboard_callback = TensorBoard(
        log_dir=log_dir,
        histogram_freq=1,
        update_freq='epoch'
    )
    
    # CSV Logger
    csv_logger = CSVLogger(
        os.path.join(OUTPUT_PATH, 'training_log.csv'),
        append=True
    )
    
    return [checkpoint, early_stopping, reduce_lr, tensorboard_callback, csv_logger]

# Eğitim fonksiyonu
def train_model(model, train_generator, validation_generator, steps_per_epoch, validation_steps, callbacks, initial_epoch=0):
    """Modeli eğitir."""
    # Optimizer
    optimizer = Adam(learning_rate=INITIAL_LEARNING_RATE)
    
    # Modeli derle
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Eğitim başlangıç zamanı
    training_start_time = time.time()
    print(f"\nEğitim başlıyor: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Başlangıç epoch: {initial_epoch}, Bitiş epoch: {EPOCHS}")
    
    # Modeli eğit
    try:
        history = model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=EPOCHS,
            initial_epoch=initial_epoch,
            validation_data=validation_generator,
            validation_steps=validation_steps,
            callbacks=callbacks,
            verbose=1
        )
        print("\nİlk eğitim aşaması tamamlandı.")
        
        # Eğitim durumunu kaydet
        save_training_state(EPOCHS, history)
        
        # Eğitim süresini hesapla
        training_time = time.time() - training_start_time
        hours, remainder = divmod(training_time, 3600)
        minutes, seconds = divmod(remainder, 60)
        print(f"Eğitim süresi: {int(hours)} saat, {int(minutes)} dakika, {int(seconds)} saniye")
        
        return history, model
    except Exception as e:
        print(f"\nEğitim sırasında hata oluştu: {e}")
        # En son kaydedilen modeli yüklemeye çalışalım
        try:
            best_model_path = os.path.join(OUTPUT_PATH, 'aloe_vera_model_best.h5')
            if os.path.exists(best_model_path):
                print(f"En son kaydedilen model yükleniyor: {best_model_path}")
                model = load_model(best_model_path)
                print("Model başarıyla yüklendi.")
                return None, model
            else:
                print("Kaydedilmiş model bulunamadı.")
                return None, model
        except Exception as load_error:
            print(f"Model yüklenirken hata oluştu: {load_error}")
            return None, model

# Fine-tuning fonksiyonu
def fine_tune_model(model, base_model, train_generator, validation_generator, steps_per_epoch, validation_steps, callbacks, initial_epoch=0):
    """Modeli fine-tune eder."""
    print("\nFine-tuning uygulanıyor...")
    
    # Temel modelin son katmanlarını eğitime dahil edelim
    base_model.trainable = True
    for layer in base_model.layers[:-FINE_TUNING_LAYERS]:
        layer.trainable = False
    
    # Fine-tuning için YENİ bir optimizer oluşturalım
    fine_tuning_optimizer = Adam(learning_rate=INITIAL_LEARNING_RATE/10)  # Daha düşük öğrenme oranı
    
    # Modeli yeniden derleyelim
    model.compile(
        optimizer=fine_tuning_optimizer,  # Yeni optimizer
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Eğitilebilir parametrelerin sayısını görelim
    trainable_count = sum(layer.count_params() for layer in model.layers if layer.trainable)
    non_trainable_count = sum(layer.count_params() for layer in model.layers if not layer.trainable)
    print(f"Eğitilebilir parametreler: {trainable_count:,}")
    print(f"Eğitilemez parametreler: {non_trainable_count:,}")
    
    # Fine-tuning başlangıç zamanı
    fine_tuning_start_time = time.time()
    
    # Fine-tuning için modeli eğitelim
    try:
        history_fine = model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=initial_epoch + FINE_TUNING_EPOCHS,
            initial_epoch=initial_epoch,
            validation_data=validation_generator,
            validation_steps=validation_steps,
            callbacks=callbacks,
            verbose=1
        )
        print("\nFine-tuning tamamlandı.")
        
        # Eğitim durumunu kaydet
        save_training_state(initial_epoch + FINE_TUNING_EPOCHS, history_fine, fine_tuning=True)
        
        # Fine-tuning süresini hesapla
        fine_tuning_time = time.time() - fine_tuning_start_time
        hours, remainder = divmod(fine_tuning_time, 3600)
        minutes, seconds = divmod(remainder, 60)
        print(f"Fine-tuning süresi: {int(hours)} saat, {int(minutes)} dakika, {int(seconds)} saniye")
        
        return history_fine, model
    except Exception as e:
        print(f"\nFine-tuning sırasında hata oluştu: {e}")
        # En son kaydedilen modeli yüklemeye çalışalım
        try:
            best_model_path = os.path.join(OUTPUT_PATH, 'aloe_vera_model_best.h5')
            if os.path.exists(best_model_path):
                print(f"En son kaydedilen model yükleniyor: {best_model_path}")
                model = load_model(best_model_path)
                print("Model başarıyla yüklendi.")
                return None, model
            else:
                print("Kaydedilmiş model bulunamadı.")
                return None, model
        except Exception as load_error:
            print(f"Model yüklenirken hata oluştu: {load_error}")
            return None, model

# Eğitim sonuçlarını görselleştir
def visualize_training_results(history, title_prefix=""):
    """Eğitim sonuçlarını görselleştirir."""
    plt.figure(figsize=(15, 5))
    
    # Doğruluk grafiği
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Eğitim Doğruluğu')
    plt.plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu')
    plt.title(f'{title_prefix} Model Doğruluğu')
    plt.xlabel('Epoch')
    plt.ylabel('Doğruluk')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Kayıp grafiği
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Eğitim Kaybı')
    plt.plot(history.history['val_loss'], label='Doğrulama Kaybı')
    plt.title(f'{title_prefix} Model Kaybı')
    plt.xlabel('Epoch')
    plt.ylabel('Kayıp')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, f'aloe_vera_{title_prefix.lower().replace(" ", "_")}_curves.png'))
    # plt.show() satırı kaldırıldı
    
    # Öğrenme oranı grafiği (eğer varsa)
    if 'lr' in history.history:
        plt.figure(figsize=(10, 4))
        plt.plot(history.history['lr'])
        plt.title(f'{title_prefix} Öğrenme Oranı')
        plt.xlabel('Epoch')
        plt.ylabel('Öğrenme Oranı')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.yscale('log')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_PATH, f'aloe_vera_{title_prefix.lower().replace(" ", "_")}_learning_rate.png'))
        # plt.show() satırı kaldırıldı

# Modeli değerlendir
def evaluate_model(model, test_generator, test_steps, class_names):
    """Modeli test seti üzerinde değerlendirir."""
    print("\nTest seti üzerinde model değerlendirmesi:")
    evaluation = model.evaluate(test_generator, steps=test_steps, verbose=1)
    print(f"Test Kaybı: {evaluation[0]:.4f}")
    print(f"Test Doğruluğu: {evaluation[1]:.4f}")
    
    # Confusion matrix oluşturalım
    print("\nConfusion matrix hesaplanıyor...")
    test_generator.reset()
    y_pred = model.predict(test_generator, steps=test_steps, verbose=1)
    y_pred_classes = (y_pred > 0.5).astype(int)
    y_true = test_generator.classes
    
    # Confusion matrix hesaplayalım
    cm = confusion_matrix(y_true, y_pred_classes)
    
    # Confusion matrix'i görselleştirelim
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('Gerçek Değer')
    plt.xlabel('Tahmin')
    plt.savefig(os.path.join(OUTPUT_PATH, 'aloe_vera_confusion_matrix.png'))
    # plt.show() satırı kaldırıldı
    
    # Sınıflandırma raporu
    print("\nSınıflandırma Raporu:")
    classification_rep = classification_report(
        y_true, 
        y_pred_classes, 
        target_names=class_names
    )
    print(classification_rep)
    
    # ROC eğrisi ve AUC hesaplama
    print("\nROC eğrisi ve AUC hesaplanıyor...")
    fpr, tpr, thresholds = roc_curve(y_true, y_pred.flatten())
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC eğrisi (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(OUTPUT_PATH, 'aloe_vera_roc_curve.png'))
    # plt.show() satırı kaldırıldı
    
    # Optimal eşik değeri hesaplama
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    print(f"Optimal eşik değeri: {optimal_threshold:.4f}")
    
    # Farklı eşik değerleri için doğruluk hesaplama
    thresholds_to_try = np.arange(0.1, 1.0, 0.1)
    accuracies = []
    
    for threshold in thresholds_to_try:
        y_pred_threshold = (y_pred > threshold).astype(int)
        accuracy = np.mean(y_pred_threshold.flatten() == y_true)
        accuracies.append(accuracy)
    
    # Eşik değeri vs. doğruluk grafiği
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds_to_try, accuracies, marker='o')
    plt.axvline(x=optimal_threshold, color='r', linestyle='--', label=f'Optimal Eşik: {optimal_threshold:.2f}')
    plt.title('Eşik Değeri vs. Doğruluk')
    plt.xlabel('Eşik Değeri')
    plt.ylabel('Doğruluk')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.savefig(os.path.join(OUTPUT_PATH, 'aloe_vera_threshold_accuracy.png'))
    # plt.show() satırı kaldırıldı
    
    return evaluation, classification_rep, roc_auc, optimal_threshold

# Örnek tahminleri görselleştir
def visualize_predictions(model, test_generator, threshold=0.5):
    """Örnek tahminleri görselleştirir."""
    print("\nÖrnek tahminler görselleştiriliyor...")
    test_generator.reset()
    batch_x, batch_y = next(test_generator)
    
    # İlk 10 görüntüyü ve tahminleri gösterelim
    plt.figure(figsize=(20, 10))
    for i in range(min(10, len(batch_x))):
        plt.subplot(2, 5, i+1)
        plt.imshow(batch_x[i])
        
        # Tahmin yapalım
        pred = model.predict(np.expand_dims(batch_x[i], axis=0))[0][0]
        pred_class = "Hasta" if pred > threshold else "Sağlıklı"
        true_class = "Hasta" if batch_y[i] > 0.5 else "Sağlıklı"
        
        # Doğru/yanlış renklendirme
        title_color = 'green' if pred_class == true_class else 'red'
        
        plt.title(f"Tahmin: {pred_class}\nGerçek: {true_class}\nOlasılık: {pred:.2f}", 
                color=title_color)
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, 'aloe_vera_predictions.png'))
    # plt.show() satırı kaldırıldı
    
    # Doğru ve yanlış tahminleri ayrı ayrı göster
    test_generator.reset()
    all_images = []
    all_labels = []
    all_preds = []
    
    # Test setindeki tüm görüntüleri topla
    for i in range(min(10, test_generator.samples // BATCH_SIZE)):
        batch_x, batch_y = next(test_generator)
        batch_preds = model.predict(batch_x)
        
        for j in range(len(batch_x)):
            all_images.append(batch_x[j])
            all_labels.append(batch_y[j])
            all_preds.append(batch_preds[j][0])
    
    # Doğru ve yanlış tahminleri ayır
    correct_indices = [i for i in range(len(all_images)) if (all_preds[i] > threshold) == (all_labels[i] > 0.5)]
    wrong_indices = [i for i in range(len(all_images)) if (all_preds[i] > threshold) != (all_labels[i] > 0.5)]
    
    # Doğru tahminleri göster
    if correct_indices:
        plt.figure(figsize=(20, 10))
        for i, idx in enumerate(correct_indices[:10]):
            plt.subplot(2, 5, i+1)
            plt.imshow(all_images[idx])
            
            pred_class = "Hasta" if all_preds[idx] > threshold else "Sağlıklı"
            true_class = "Hasta" if all_labels[idx] > 0.5 else "Sağlıklı"
            
            plt.title(f"Tahmin: {pred_class}\nGerçek: {true_class}\nOlasılık: {all_preds[idx]:.2f}", 
                    color='green')
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_PATH, 'aloe_vera_correct_predictions.png'))
        # plt.show() satırı kaldırıldı
    
    # Yanlış tahminleri göster
    if wrong_indices:
        plt.figure(figsize=(20, 10))
        for i, idx in enumerate(wrong_indices[:10]):
            plt.subplot(2, 5, i+1)
            plt.imshow(all_images[idx])
            
            pred_class = "Hasta" if all_preds[idx] > threshold else "Sağlıklı"
            true_class = "Hasta" if all_labels[idx] > 0.5 else "Sağlıklı"
            
            plt.title(f"Tahmin: {pred_class}\nGerçek: {true_class}\nOlasılık: {all_preds[idx]:.2f}", 
                    color='red')
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_PATH, 'aloe_vera_wrong_predictions.png'))
        # plt.show() satırı kaldırıldı

# Grad-CAM görselleştirmesi
def visualize_gradcam(model, test_generator, threshold=0.5):
    """Grad-CAM görselleştirmesi oluşturur."""
    print("\nGrad-CAM görselleştirmesi oluşturuluyor...")
    try:
        # Son konvolüsyon katmanını bulalım
        last_conv_layer = None
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer = layer.name
                break
    
        if last_conv_layer:
            # Grad-CAM fonksiyonu
            def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
                grad_model = Model(
                    inputs=[model.inputs],
                    outputs=[model.get_layer(last_conv_layer_name).output, model.output]
                )
                
                with tf.GradientTape() as tape:
                    last_conv_layer_output, preds = grad_model(img_array)
                    if pred_index is None:
                        pred_index = tf.argmax(preds[0])
                    class_channel = preds[:, pred_index]
                    
                grads = tape.gradient(class_channel, last_conv_layer_output)
                pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
                
                last_conv_layer_output = last_conv_layer_output[0]
                heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
                heatmap = tf.squeeze(heatmap)
                
                heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
                return heatmap.numpy()
    
            # Test setinden bir görüntü alalım
            test_generator.reset()
            img_batch, label_batch = next(test_generator)
            
            # İlk 6 görüntü için Grad-CAM uygulayalım
            plt.figure(figsize=(20, 15))
            for i in range(min(6, len(img_batch))):
                img = img_batch[i]
                img_array = np.expand_dims(img, axis=0)
                
                # Tahmin
                preds = model.predict(img_array)
                pred_class = "Hasta" if preds[0][0] > threshold else "Sağlıklı"
                true_class = "Hasta" if label_batch[i] > 0.5 else "Sağlıklı"
                
                # Grad-CAM
                heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer)
                
                # Görüntü üzerine heatmap'i yerleştirelim
                plt.subplot(2, 3, i+1)
                
                # Orijinal görüntü
                plt.imshow(img)
                
                # Heatmap'i ekleyelim
                plt.imshow(heatmap, cmap='jet', alpha=0.5)
                
                # Doğru/yanlış renklendirme
                title_color = 'green' if pred_class == true_class else 'red'
                
                plt.title(f"Tahmin: {pred_class}\nGerçek: {true_class}\nOlasılık: {preds[0][0]:.2f}", 
                        color=title_color)
                plt.axis('off')
                
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_PATH, 'aloe_vera_gradcam.png'))
            # plt.show() satırı kaldırıldı
            
            # Sağlıklı ve hasta örnekler için ayrı ayrı Grad-CAM
            test_generator.reset()
            healthy_images = []
            sick_images = []
            healthy_labels = []
            sick_labels = []
            
            # Sağlıklı ve hasta görüntüleri topla
            for i in range(min(5, test_generator.samples // BATCH_SIZE)):
                batch_x, batch_y = next(test_generator)
                
                for j in range(len(batch_x)):
                    if batch_y[j] > 0.5:  # Hasta
                        sick_images.append(batch_x[j])
                        sick_labels.append(batch_y[j])
                    else:  # Sağlıklı
                        healthy_images.append(batch_x[j])
                        healthy_labels.append(batch_y[j])
                
                if len(healthy_images) >= 3 and len(sick_images) >= 3:
                    break
            
            # Sağlıklı örnekler için Grad-CAM
            plt.figure(figsize=(15, 5))
            for i in range(min(3, len(healthy_images))):
                img = healthy_images[i]
                img_array = np.expand_dims(img, axis=0)
                
                # Tahmin
                preds = model.predict(img_array)
                pred_class = "Hasta" if preds[0][0] > threshold else "Sağlıklı"
                
                # Grad-CAM
                heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer)
                
                plt.subplot(1, 3, i+1)
                plt.imshow(img)
                plt.imshow(heatmap, cmap='jet', alpha=0.5)
                plt.title(f"Sağlıklı Örnek\nTahmin: {pred_class}\nOlasılık: {preds[0][0]:.2f}")
                plt.axis('off')
            
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_PATH, 'aloe_vera_gradcam_healthy.png'))
            # plt.show() satırı kaldırıldı
            
            # Hasta örnekler için Grad-CAM
            plt.figure(figsize=(15, 5))
            for i in range(min(3, len(sick_images))):
                img = sick_images[i]
                img_array = np.expand_dims(img, axis=0)
                
                # Tahmin
                preds = model.predict(img_array)
                pred_class = "Hasta" if preds[0][0] > threshold else "Sağlıklı"
                
                # Grad-CAM
                heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer)
                
                plt.subplot(1, 3, i+1)
                plt.imshow(img)
                plt.imshow(heatmap, cmap='jet', alpha=0.5)
                plt.title(f"Hasta Örnek\nTahmin: {pred_class}\nOlasılık: {preds[0][0]:.2f}")
                plt.axis('off')
            
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_PATH, 'aloe_vera_gradcam_sick.png'))
            # plt.show() satırı kaldırıldı
        else:
            print("Son konvolüsyon katmanı bulunamadı.")
    except Exception as e:
        print(f"Grad-CAM görselleştirmesi sırasında hata oluştu: {e}")

# Eğitim sonuçlarını kaydet
def save_training_results(dataset_stats, evaluation, classification_rep, roc_auc, optimal_threshold, training_time):
    """Eğitim sonuçlarını bir metin dosyasına kaydeder."""
    print("\nEğitim sonuçları kaydediliyor...")
    with open(os.path.join(OUTPUT_PATH, 'training_results.txt'), 'w') as f:
        f.write(f"Eğitim Tamamlandı: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write(f"Veri Seti İstatistikleri:\n")
        f.write(f"Eğitim seti: {dataset_stats['train_healthy']} sağlıklı, {dataset_stats['train_sick']} hasta görüntü (Toplam: {dataset_stats['train_healthy'] + dataset_stats['train_sick']})\n")
        f.write(f"Doğrulama seti: {dataset_stats['val_healthy']} sağlıklı, {dataset_stats['val_sick']} hasta görüntü (Toplam: {dataset_stats['val_healthy'] + dataset_stats['val_sick']})\n")
        f.write(f"Test seti: {dataset_stats['test_healthy']} sağlıklı, {dataset_stats['test_sick']} hasta görüntü (Toplam: {dataset_stats['test_healthy'] + dataset_stats['test_sick']})\n\n")
        
        f.write(f"Model Parametreleri:\n")
        f.write(f"Model: ResNet50\n")
        f.write(f"Görüntü Boyutu: {IMG_SIZE}x{IMG_SIZE}\n")
        f.write(f"Batch Size: {BATCH_SIZE}\n")
        f.write(f"Başlangıç Öğrenme Oranı: {INITIAL_LEARNING_RATE}\n\n")
        
        # Eğitim süresi
        hours, remainder = divmod(training_time, 3600)
        minutes, seconds = divmod(remainder, 60)
        f.write(f"Eğitim Süresi: {int(hours)} saat, {int(minutes)} dakika, {int(seconds)} saniye\n\n")
        
        f.write(f"Test Sonuçları:\n")
        f.write(f"Test Kaybı: {evaluation[0]:.4f}\n")
        f.write(f"Test Doğruluğu: {evaluation[1]:.4f}\n")
        f.write(f"AUC: {roc_auc:.4f}\n")
        f.write(f"Optimal Eşik Değeri: {optimal_threshold:.4f}\n\n")
        
        f.write("Sınıflandırma Raporu:\n")
        f.write(classification_rep)

# TensorFlow Lite modeli oluştur
def create_tflite_model(model):
    """TensorFlow Lite modeli oluşturur."""
    print("\nTensorFlow Lite modeli oluşturuluyor...")
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]  # Boyutu küçültmek için optimizasyon
        tflite_model = converter.convert()
        
        # TFLite modelini kaydet
        tflite_path = os.path.join(OUTPUT_PATH, 'aloe_vera_model.tflite')
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        print(f"TFLite modeli başarıyla kaydedildi: {tflite_path}")
        
        # TFLite model boyutu
        tflite_size = os.path.getsize(tflite_path) / (1024 * 1024)
        print(f"TFLite model boyutu: {tflite_size:.2f} MB")
        
        return True
    except Exception as e:
        print(f"TFLite dönüşümü sırasında hata oluştu: {e}")
        return False

# Ana fonksiyon
def main():
    """Ana fonksiyon."""
    # Yolları kontrol et
    if not check_paths():
        print("Yollar kontrol edilirken hata oluştu. Program sonlandırılıyor.")
        return
    
    # Veri seti istatistiklerini göster
    dataset_stats = show_dataset_stats()
    
    # Veri jeneratörlerini oluştur
    train_generator, validation_generator, test_generator, class_names, steps_per_epoch, validation_steps, test_steps = create_data_generators()
    
    # Eğitim durumunu kontrol et
    training_state = load_training_state()
    initial_epoch = 0
    fine_tuning_completed = False
    
    if training_state:
        initial_epoch = training_state.get('epoch', 0)
        fine_tuning_completed = training_state.get('fine_tuning', False)
        print(f"Eğitim durumu yüklendi. Başlangıç epoch: {initial_epoch}, Fine-tuning tamamlandı: {fine_tuning_completed}")
    
    # Callback'leri oluştur
    callbacks = create_callbacks()
    
    # Eğitim başlangıç zamanı
    training_start_time = time.time()
    
    # Eğitim aşaması
    if initial_epoch < EPOCHS and not fine_tuning_completed:
        # Model oluştur veya yükle
        if os.path.exists(os.path.join(OUTPUT_PATH, 'aloe_vera_model_best.h5')):
            print(f"Kaydedilmiş model yükleniyor: {os.path.join(OUTPUT_PATH, 'aloe_vera_model_best.h5')}")
            model = load_model(os.path.join(OUTPUT_PATH, 'aloe_vera_model_best.h5'))
            # Base model'i al
            base_model = None
            for layer in model.layers:
                if isinstance(layer, tf.keras.models.Model):
                    base_model = layer
                    break
            if base_model is None:
                print("Base model bulunamadı, yeni model oluşturuluyor...")
                model, base_model = create_model()
        else:
            print("Model oluşturuluyor...")
            model, base_model = create_model()
        
        # İlk eğitim aşaması
        if initial_epoch < EPOCHS:
            print(f"İlk eğitim aşaması başlıyor (Epoch {initial_epoch} - {EPOCHS})...")
            history, model = train_model(model, train_generator, validation_generator, steps_per_epoch, validation_steps, callbacks, initial_epoch)
            
            if history:
                visualize_training_results(history, "İlk Eğitim")
            
            initial_epoch = EPOCHS
    
    # Fine-tuning aşaması
    if initial_epoch >= EPOCHS and not fine_tuning_completed:
        # En iyi modeli yükle
        if os.path.exists(os.path.join(OUTPUT_PATH, 'aloe_vera_model_best.h5')):
            print(f"En iyi model yükleniyor: {os.path.join(OUTPUT_PATH, 'aloe_vera_model_best.h5')}")
            model = load_model(os.path.join(OUTPUT_PATH, 'aloe_vera_model_best.h5'))
            # Base model'i al
            base_model = None
            for layer in model.layers:
                if isinstance(layer, tf.keras.models.Model):
                    base_model = layer
                    break
            if base_model is None:
                print("Base model bulunamadı, fine-tuning yapılamıyor...")
                return
        else:
            print("Kaydedilmiş model bulunamadı, fine-tuning yapılamıyor...")
            return
        
        # Fine-tuning
        print(f"Fine-tuning başlıyor (Epoch {initial_epoch} - {initial_epoch + FINE_TUNING_EPOCHS})...")
        history_fine, model = fine_tune_model(model, base_model, train_generator, validation_generator, steps_per_epoch, validation_steps, callbacks, initial_epoch)
        
        if history_fine:
            visualize_training_results(history_fine, "Fine-tuning")
        
        fine_tuning_completed = True
    
    # Eğitim tamamlandı, değerlendirme aşaması
    if fine_tuning_completed or (training_state and training_state.get('fine_tuning', False)):
        # En iyi modeli yükle
        if os.path.exists(os.path.join(OUTPUT_PATH, 'aloe_vera_model_best.h5')):
            print(f"En iyi model yükleniyor: {os.path.join(OUTPUT_PATH, 'aloe_vera_model_best.h5')}")
            model = load_model(os.path.join(OUTPUT_PATH, 'aloe_vera_model_best.h5'))
        else:
            print("Kaydedilmiş model bulunamadı, değerlendirme yapılamıyor...")
            return
        
        # Modeli değerlendir
        evaluation, classification_rep, roc_auc, optimal_threshold = evaluate_model(model, test_generator, test_steps, class_names)
        
        # Örnek tahminleri görselleştir
        visualize_predictions(model, test_generator, optimal_threshold)
        
        # Grad-CAM görselleştirmesi
        visualize_gradcam(model, test_generator, optimal_threshold)
        
        # Son modeli kaydet
        model.save(os.path.join(OUTPUT_PATH, 'aloe_vera_model_final.h5'))
        print(f"\nSon model kaydedildi: {os.path.join(OUTPUT_PATH, 'aloe_vera_model_final.h5')}")
        
        # TensorFlow Lite modeli oluştur
        create_tflite_model(model)
        
        # Eğitim süresi
        training_time = time.time() - training_start_time
        
        # Eğitim sonuçlarını kaydet
        save_training_results(dataset_stats, evaluation, classification_rep, roc_auc, optimal_threshold, training_time)
        
        # Toplam süre
        total_time = time.time() - start_time
        hours, remainder = divmod(total_time, 3600)
        minutes, seconds = divmod(remainder, 60)
        print(f"\nToplam işlem süresi: {int(hours)} saat, {int(minutes)} dakika, {int(seconds)} saniye")
        
        print("\nİşlem tamamlandı! Tüm sonuçlar ve modeller şu dizine kaydedildi:")
        print(OUTPUT_PATH)
    
    # Belleği temizle
    clear_memory()

# Ana programı çalıştır
if __name__ == "__main__":
    main()