# TEIPG Akıllı Bitki Takibi - AI Model Eğitim Kodları

Bu repository, TEIPG (Teknoloji Entegre İnovatif Proje Geliştirme) Akıllı Bitki Takibi sisteminin yapay zeka modellerinin eğitim kodlarını içermektedir. Sistem, IoT sensörler, kamera sistemleri ve deep learning modelleri kullanarak otomatik bitki bakımı ve hastalık tespiti yapmaktadır.

## 🏗️ Sistem Mimarisi

### Genel Sistem Bileşenleri
- **Sensör Sistemleri**: Nem sensörleri, otomatik sulama kontrolü
- **Görüntü İşleme**: Sabit kameralar ile bitki görüntü analizi  
- **AI Modelleri**: Tür tanıma ve hastalık tespiti
- **Mobil Uygulama**: Kullanıcı arayüzü ve kontrol paneli

### AI Model Hiyerarşisi
```
├── Genel Hastalık Tespiti (Binary Classification)
├── Tür Tanıma (31 Sınıf Multi-Classification) 
└── Türe Özel Hastalık Modelleri
    ├── Kaktüs Hastalık Tespiti
    ├── Aloe Vera Hastalık Tespiti
    ├── Yılan Bitkisi Hastalık Tespiti
    ├── Sukulent Hastalık Tespiti
    └── Barış Çiçeği Hastalık Tespiti
```

## 📊 Model Detayları

### 1. Genel Hastalık Tespiti Modeli
**Dosya**: `genelhasta_train.py`

**Teknik Özellikler**:
- **Mimari**: EfficientNetB3 + Transfer Learning
- **Sınıflandırma**: Binary (Sağlıklı/Hasta)
- **Input Boyutu**: 224x224x3
- **Veri Seti**: 592 sağlıklı + 593 hasta görsel
- **Eğitim Stratejisi**: 2-aşamalı (Frozen → Fine-tuning)

**Özellikler**:
- Ev bitkileri için özelleştirilmiş data augmentation
- Class weight balancing
- Early stopping ve learning rate scheduling
- Kapsamlı model değerlendirme ve görselleştirme
- Mobil deployment için TFLite dönüşümü

**Performans Hedefi**: %70+ accuracy (küçük veri seti için)

### 2. Bitki Türü Tanıma Modeli  
**Dosya**: `turtespit_train.py`

**Teknik Özellikler**:
- **Mimari**: EfficientNetB0 + Custom Classification Head
- **Sınıflandırma**: 31 sınıf (Multi-class)
- **Veri Dağılımı**: ~10,324 toplam görsel
  - Train: 7,207 görsel
  - Validation: 1,530 görsel  
  - Test: 1,587 görsel

**Desteklenen Bitki Türleri**:
```
Afrika Menekşesi, Aloe Vera, Anthurium, Areka Palmiyesi, Atatürk Çiçeği,
Bambu Çiçeği, Begonia, Benekli Bitki, Dracaena, Dua Çiçeği, Döner Filizesi,
Ejderha, Fil Kulağı, Kaktüs, Kalathea, Karayel Bitkisi, Kızılcıklı, 
Monstera, Orkide, Pathos, Paz Ağacı, Paz Kırığı, Samanyolu Çiçeği, 
Sukulent, Tüğger Çiçeği, Yeşim Bitkisi, Yılan Çiçeği, ZZ Bitkisi, 
Çin Hanımyağı, Çin Para Bitkisi, Şeflera
```

**Gelişmiş Özellikler**:
- Top-3 ve Top-5 accuracy metrikleri
- Test Time Augmentation (TTA)
- Comprehensive confusion matrix analizi
- Label smoothing (0.1)
- Sınıf bazında detaylı performans analizi

### 3. Türe Özel Hastalık Tespiti Modelleri

#### 3.1 Kaktüs Hastalık Tespiti
**Dosya**: `cactus_train.py`

**Teknik Özellikler**:
- **Mimari**: ResNet50 + Transfer Learning
- **Özelleştirmeler**: Kaktüs morfolojisi için optimize data augmentation
- **Batch Size**: 32 (GPU optimize)
- **Epochs**: 100 (2-aşamalı eğitim)

**Kaktüse Özel Augmentation**:
- Rotasyon: ±30° (kaktüs simetrisi)
- Zoom: ±20% (mesafe varyasyonu)
- Parlaklık: 80-120% (çöl ışık koşulları)
- Dikey/yatay flip (kaktüs orientasyonu)

#### 3.2 Aloe Vera Hastalık Tespiti
**Dosya**: `aloevera_train.py`

**Teknik Özellikler**:
- **Mimari**: ResNet50 + Custom Head
- **Regularization**: L2 regularization + Dropout (0.5, 0.3, 0.2)
- **Optimization**: Adam optimizer + ReduceLROnPlateau
- **Visualization**: Grad-CAM analizi

**Aloe Vera Özel Özellikleri**:
- Yaprak doku analizi için özelleştirilmiş
- Çok katmanlı dense layers (1024→512→256)
- Threshold optimization
- Detaylı örnek tahmin görselleştirmesi

#### 3.3 Yılan Bitkisi Hastalık Tespiti
**Dosya**: `yılanbitkisi_train.py`

**Teknik Özellikler**:
- **Multi-Model Ensemble**: ResNet50 + EfficientNetB0 + DenseNet121
- **Ensemble Yöntemleri**: Simple Average, Weighted Average
- **TTA**: 10 augmentation ile test-time augmentation
- **Güvenli Eğitim**: Exception handling ve checkpoint recovery

**Gelişmiş Özellikler**:
- Model karşılaştırması ve ensemble optimizasyonu
- Kapsamlı hata yakalama ve recovery
- Mobil deployment için çoklu format export
- Performans benchmarking

#### 3.4 Sukulent Hastalık Tespiti  
**Dosya**: `sucullent_train.py`

**Teknik Özellikler**:
- **Mimari**: MobileNetV2 (mobil optimize)
- **2-Aşamalı Eğitim**: Base frozen (15 epoch) → Fine-tuning (35 epoch)
- **Gelişmiş Metrikler**: AUC, Precision, Recall, F1-Score
- **Memory Optimization**: Bellek temizleme ve garbage collection

**MobileNetV2 Optimizasyonları**:
- CPU/mobil cihazlar için optimize
- Quantized TFLite model üretimi
- Düşük bellek kullanımı
- Hızlı inference süresi

#### 3.5 Barış Çiçeği Hastalık Tespiti
**Dosya**: `bariscicegi_train.py`

**Teknik Özellikler**:
- **Mimari**: MobileNetV2 + Regularization
- **Hedef Performans**: %90+ Accuracy, 0.90+ F1-Score
- **Agresif Augmentation**: Küçük veri seti için optimize
- **Hata Düzeltmeleri**: History birleştirme ve memory management

**Küçük Dataset Optimizasyonları**:
- Çok agresif data augmentation (40° rotasyon, %30 shift)
- Yüksek dropout oranları (0.5)
- L2 regularization (0.01)
- Uzun patience (20 epoch)

## 🔧 Teknik Implementasyon

### Ortak Teknik Özellikler

#### Data Augmentation Stratejileri
```python
# Ev bitkileri için optimize augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25-40,      # Bitki türüne göre
    width_shift_range=0.15-0.3,
    height_shift_range=0.15-0.3,
    shear_range=0.1-0.3,
    zoom_range=0.2-0.4,
    horizontal_flip=True,
    brightness_range=[0.6-0.8, 1.2-1.4],  # Ev ışığı simülasyonu
    channel_shift_range=0.1-0.3,
    fill_mode='nearest'
)