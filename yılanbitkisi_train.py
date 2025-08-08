import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import StratifiedKFold
import tensorflow as tf
from tensorflow.keras.applications import ResNet50, EfficientNetB0, DenseNet121
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization, Concatenate, Input
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.optimizers import Adam, SGD
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, LearningRateScheduler
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import plot_model
import time
import json
import shutil
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# GPU/CPU optimizasyonu
try:
    physical_devices = tf.config.list_physical_devices('GPU')
    if len(physical_devices) > 0:
        tf.config.experimental.set_memory_growth(physical_devices[0], True)
        print("🚀 GPU kullanılıyor")
    else:
        print("💻 CPU kullanılıyor")
        tf.config.threading.set_intra_op_parallelism_threads(0)
        tf.config.threading.set_inter_op_parallelism_threads(0)
except:
    print("💻 CPU kullanılıyor")

class FinalSnakePlantDetector:
    def __init__(self, dataset_path="dataset_split", img_size=(224, 224), batch_size=16):
        self.dataset_path = dataset_path
        self.img_size = img_size
        self.batch_size = batch_size
        self.models = {}
        self.histories = {}
        self.class_names = ['healthy', 'sick']
        self.results_dir = f"training_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Sonuç klasörlerini oluştur
        self.create_result_directories()
        
        print("🌱 Final Snake Plant Hastalık Tespit Sistemi")
        print(f"📊 Görsel boyutu: {img_size}")
        print(f"📦 Batch boyutu: {batch_size}")
        print(f"📁 Sonuçlar klasörü: {self.results_dir}")
        
    def create_result_directories(self):
        """Sonuç klasörlerini oluştur"""
        directories = [
            self.results_dir,
            f"{self.results_dir}/models",
            f"{self.results_dir}/models/keras",
            f"{self.results_dir}/models/savedmodel",
            f"{self.results_dir}/models/tflite",
            f"{self.results_dir}/plots",
            f"{self.results_dir}/reports",
            f"{self.results_dir}/logs"
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
        
        print(f"📁 Sonuç klasörleri oluşturuldu: {self.results_dir}")
    
    def analyze_dataset(self):
        """Veri setini analiz et"""
        print("\n📊 Veri Seti Analizi...")
        
        analysis = {}
        total_images = 0
        
        for split in ['train', 'valid', 'test']:
            split_path = os.path.join(self.dataset_path, split)
            analysis[split] = {}
            
            for class_name in self.class_names:
                class_path = os.path.join(split_path, class_name)
                if os.path.exists(class_path):
                    count = len([f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                    analysis[split][class_name] = count
                    total_images += count
                else:
                    analysis[split][class_name] = 0
        
        # Analiz sonuçlarını yazdır
        print("\n📈 Veri Seti Dağılımı:")
        for split, classes in analysis.items():
            print(f"\n{split.upper()}:")
            for class_name, count in classes.items():
                print(f"  {class_name}: {count} görsel")
        
        print(f"\n📊 Toplam görsel sayısı: {total_images}")
        
        # Görselleştirme
        self.plot_dataset_distribution(analysis)
        
        return analysis
    
    def plot_dataset_distribution(self, analysis):
        """Veri seti dağılımını görselleştir"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Split bazında dağılım
        splits = list(analysis.keys())
        healthy_counts = [analysis[split]['healthy'] for split in splits]
        sick_counts = [analysis[split]['sick'] for split in splits]
        
        x = np.arange(len(splits))
        width = 0.35
        
        axes[0].bar(x - width/2, healthy_counts, width, label='Healthy', color='lightgreen')
        axes[0].bar(x + width/2, sick_counts, width, label='Sick', color='lightcoral')
        axes[0].set_xlabel('Veri Seti Bölümü')
        axes[0].set_ylabel('Görsel Sayısı')
        axes[0].set_title('Veri Seti Dağılımı')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(splits)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Toplam sınıf dağılımı
        total_healthy = sum(healthy_counts)
        total_sick = sum(sick_counts)
        
        axes[1].pie([total_healthy, total_sick], 
                   labels=['Healthy', 'Sick'], 
                   autopct='%1.1f%%',
                   colors=['lightgreen', 'lightcoral'])
        axes[1].set_title('Toplam Sınıf Dağılımı')
        
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/plots/dataset_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_optimized_generators(self):
        """Optimize edilmiş data augmentation"""
        print("\n🔧 Optimize Edilmiş Data Augmentation...")
        
        # Eğitim için dengeli augmentation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=30,
            width_shift_range=0.25,
            height_shift_range=0.25,
            shear_range=0.25,
            zoom_range=0.25,
            horizontal_flip=True,
            vertical_flip=True,
            brightness_range=[0.8, 1.2],
            channel_shift_range=0.15,
            fill_mode='nearest'
        )
        
        # Test-time augmentation
        tta_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1
        )
        
        # Validasyon ve test
        val_test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Generatörler
        train_generator = train_datagen.flow_from_directory(
            os.path.join(self.dataset_path, 'train'),
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=True,
            seed=42
        )
        
        validation_generator = val_test_datagen.flow_from_directory(
            os.path.join(self.dataset_path, 'valid'),
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        test_generator = val_test_datagen.flow_from_directory(
            os.path.join(self.dataset_path, 'test'),
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        tta_generator = tta_datagen.flow_from_directory(
            os.path.join(self.dataset_path, 'test'),
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        print(f"✅ Eğitim: {train_generator.samples} görsel")
        print(f"✅ Validasyon: {validation_generator.samples} görsel")
        print(f"✅ Test: {test_generator.samples} görsel")
        
        return train_generator, validation_generator, test_generator, tta_generator
    
    def build_optimized_resnet(self, name="OptimizedResNet50"):
        """Optimize edilmiş ResNet50"""
        print(f"\n🏗️ {name} Oluşturuluyor...")
        
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        # Son 30 katmanı eğitilebilir yap
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        
        # Optimize edilmiş sınıflandırma başlığı
        x = base_model.output
        x = GlobalAveragePooling2D(name='gap')(x)
        x = BatchNormalization(name='bn1')(x)
        x = Dense(512, activation='relu', name='dense1')(x)
        x = Dropout(0.5, name='dropout1')(x)
        x = BatchNormalization(name='bn2')(x)
        x = Dense(256, activation='relu', name='dense2')(x)
        x = Dropout(0.3, name='dropout2')(x)
        x = BatchNormalization(name='bn3')(x)
        x = Dense(128, activation='relu', name='dense3')(x)
        x = Dropout(0.2, name='dropout3')(x)
        predictions = Dense(2, activation='softmax', name='predictions')(x)
        
        model = Model(inputs=base_model.input, outputs=predictions, name=name)
        
        print(f"✅ {name} oluşturuldu - Parametreler: {model.count_params():,}")
        return model
    
    def build_optimized_efficientnet(self, name="OptimizedEfficientNet"):
        """Optimize edilmiş EfficientNet"""
        print(f"\n🏗️ {name} Oluşturuluyor...")
        
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        # Son 25 katmanı eğitilebilir yap
        for layer in base_model.layers[:-25]:
            layer.trainable = False
        
        x = base_model.output
        x = GlobalAveragePooling2D(name='gap')(x)
        x = BatchNormalization(name='bn1')(x)
        x = Dense(384, activation='relu', name='dense1')(x)
        x = Dropout(0.4, name='dropout1')(x)
        x = BatchNormalization(name='bn2')(x)
        x = Dense(192, activation='relu', name='dense2')(x)
        x = Dropout(0.3, name='dropout2')(x)
        predictions = Dense(2, activation='softmax', name='predictions')(x)
        
        model = Model(inputs=base_model.input, outputs=predictions, name=name)
        
        print(f"✅ {name} oluşturuldu - Parametreler: {model.count_params():,}")
        return model
    
    def build_optimized_densenet(self, name="OptimizedDenseNet"):
        """Optimize edilmiş DenseNet"""
        print(f"\n🏗️ {name} Oluşturuluyor...")
        
        base_model = DenseNet121(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        # Son 30 katmanı eğitilebilir yap
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        
        x = base_model.output
        x = GlobalAveragePooling2D(name='gap')(x)
        x = BatchNormalization(name='bn1')(x)
        x = Dense(448, activation='relu', name='dense1')(x)
        x = Dropout(0.5, name='dropout1')(x)
        x = BatchNormalization(name='bn2')(x)
        x = Dense(224, activation='relu', name='dense2')(x)
        x = Dropout(0.3, name='dropout2')(x)
        predictions = Dense(2, activation='softmax', name='predictions')(x)
        
        model = Model(inputs=base_model.input, outputs=predictions, name=name)
        
        print(f"✅ {name} oluşturuldu - Parametreler: {model.count_params():,}")
        return model
    
    def get_optimized_callbacks(self, model_name):
        """Optimize edilmiş callback sistemi"""
        callbacks = [
            EarlyStopping(
                monitor='val_accuracy',
                patience=15,
                restore_best_weights=True,
                verbose=1,
                mode='max',
                min_delta=0.001
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=8,
                min_lr=1e-7,
                verbose=1,
                cooldown=3
            ),
            ModelCheckpoint(
                f'{self.results_dir}/models/keras/best_{model_name}.keras',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1,
                mode='max'
            )
        ]
        
        return callbacks
    
    def train_model_optimized(self, model, model_name, train_gen, val_gen, epochs=50):
        """Optimize edilmiş model eğitimi"""
        print(f"\n🚀 {model_name} Optimize Eğitimi Başlıyor...")
        
        # Class weights
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(train_gen.classes),
            y=train_gen.classes
        )
        class_weight_dict = dict(enumerate(class_weights))
        print(f"⚖️ Sınıf ağırlıkları: {class_weight_dict}")
        
        # Model derleme
        model.compile(
            optimizer=Adam(learning_rate=0.0001),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        # Callbacks
        callbacks = self.get_optimized_callbacks(model_name)
        
        # Eğitim
        start_time = time.time()
        
        try:
            history = model.fit(
                train_gen,
                epochs=epochs,
                validation_data=val_gen,
                callbacks=callbacks,
                class_weight=class_weight_dict,
                verbose=1
            )
            
            training_time = time.time() - start_time
            print(f"✅ {model_name} eğitimi tamamlandı! Süre: {training_time/60:.2f} dakika")
            
            # Sonuçları kaydet
            self.models[model_name] = model
            self.histories[model_name] = history
            
            # CSV olarak kaydet
            history_df = pd.DataFrame(history.history)
            history_df.to_csv(f'{self.results_dir}/logs/{model_name}_history.csv', index=False)
            
            return model, history
            
        except Exception as e:
            print(f"❌ {model_name} eğitiminde hata: {e}")
            return None, None
    
    def train_all_models_safe(self, train_gen, val_gen, epochs=50):
        """Güvenli çoklu model eğitimi"""
        print("\n🎯 Güvenli Çoklu Model Eğitimi...")
        
        model_builders = {
            'OptimizedResNet50': self.build_optimized_resnet,
            'OptimizedEfficientNet': self.build_optimized_efficientnet,
            'OptimizedDenseNet': self.build_optimized_densenet
        }
        
        successful_models = 0
        
        for model_name, builder in model_builders.items():
            try:
                print(f"\n{'='*50}")
                print(f"🔥 {model_name} Eğitimi Başlıyor")
                print(f"{'='*50}")
                
                model = builder(model_name)
                result_model, result_history = self.train_model_optimized(
                    model, model_name, train_gen, val_gen, epochs
                )
                
                if result_model is not None:
                    successful_models += 1
                    print(f"✅ {model_name} başarıyla tamamlandı!")
                else:
                    print(f"❌ {model_name} eğitimi başarısız!")
                
            except Exception as e:
                print(f"❌ {model_name} eğitiminde kritik hata: {e}")
                continue
        
        print(f"\n📊 Toplam {successful_models}/{len(model_builders)} model başarıyla eğitildi")
        return successful_models > 0
    
    def optimized_tta_prediction(self, model, tta_generator, n_augmentations=10):
        """Optimize edilmiş TTA"""
        print(f"\n🔄 Optimize TTA ({n_augmentations} augmentation)...")
        
        predictions_list = []
        
        for i in range(n_augmentations):
            try:
                tta_generator.reset()
                predictions = model.predict(tta_generator, verbose=0)
                predictions_list.append(predictions)
            except Exception as e:
                print(f"⚠️ TTA {i+1} hatası: {e}")
                continue
        
        if len(predictions_list) == 0:
            print("❌ TTA başarısız, normal tahmin kullanılıyor")
            tta_generator.reset()
            return model.predict(tta_generator, verbose=0)
        
        # Ortalama al
        final_predictions = np.mean(predictions_list, axis=0)
        return final_predictions
    
    def evaluate_models_safe(self, test_gen, tta_gen):
        """Güvenli model değerlendirmesi"""
        print("\n📊 Güvenli Model Değerlendirmesi...")
        
        if len(self.models) == 0:
            print("❌ Değerlendirilecek model bulunamadı!")
            return {}
        
        results = {}
        
        for model_name, model in self.models.items():
            try:
                print(f"\n🔍 {model_name} Değerlendiriliyor...")
                
                # Normal tahmin
                test_gen.reset()
                predictions = model.predict(test_gen, verbose=0)
                predicted_classes = np.argmax(predictions, axis=1)
                true_classes = test_gen.classes
                
                # TTA tahmin
                tta_predictions = self.optimized_tta_prediction(model, tta_gen)
                tta_predicted_classes = np.argmax(tta_predictions, axis=1)
                
                # Metrikleri hesapla
                accuracy = accuracy_score(true_classes, predicted_classes)
                tta_accuracy = accuracy_score(true_classes, tta_predicted_classes)
                
                # Güven skorları
                confidence_scores = np.max(predictions, axis=1)
                tta_confidence_scores = np.max(tta_predictions, axis=1)
                
                results[model_name] = {
                    'accuracy': accuracy,
                    'tta_accuracy': tta_accuracy,
                    'predictions': predictions,
                    'tta_predictions': tta_predictions,
                    'true_classes': true_classes,
                    'confidence_scores': confidence_scores,
                    'tta_confidence_scores': tta_confidence_scores
                }
                
                print(f"✅ {model_name}:")
                print(f"   Normal Doğruluk: {accuracy:.4f} ({accuracy*100:.2f}%)")
                print(f"   TTA Doğruluk: {tta_accuracy:.4f} ({tta_accuracy*100:.2f}%)")
                print(f"   İyileşme: +{(tta_accuracy - accuracy)*100:.2f}%")
                
            except Exception as e:
                print(f"❌ {model_name} değerlendirmesinde hata: {e}")
                continue
        
        return results
    
    def create_safe_ensemble(self, results):
        """Güvenli ensemble sistemi"""
        print("\n🔗 Güvenli Ensemble Sistemi...")
        
        if len(results) == 0:
            print("❌ Ensemble için model bulunamadı!")
            return {}, "None"
        
        # Tüm tahminleri topla
        all_predictions = []
        all_tta_predictions = []
        model_weights = []
        
        for model_name, result in results.items():
            all_predictions.append(result['predictions'])
            all_tta_predictions.append(result['tta_predictions'])
            model_weights.append(result['tta_accuracy'])
        
        # Ağırlıkları normalize et
        model_weights = np.array(model_weights)
        if np.sum(model_weights) > 0:
            model_weights = model_weights / np.sum(model_weights)
        else:
            model_weights = np.ones(len(model_weights)) / len(model_weights)
        
        print("🏆 Model Ağırlıkları:")
        for i, (model_name, weight) in enumerate(zip(results.keys(), model_weights)):
            print(f"   {model_name}: {weight:.3f}")
        
        # Ensemble yöntemleri
        ensemble_methods = {}
        true_classes = list(results.values())[0]['true_classes']
        
        # Simple Average
        if len(all_tta_predictions) > 0:
            simple_avg = np.mean(all_tta_predictions, axis=0)
            ensemble_methods['Simple Average'] = {
                'predictions': simple_avg,
                'accuracy': accuracy_score(true_classes, np.argmax(simple_avg, axis=1))
            }
        
        # Weighted Average
        if len(all_tta_predictions) > 0:
            weighted_avg = np.average(all_tta_predictions, axis=0, weights=model_weights)
            ensemble_methods['Weighted Average'] = {
                'predictions': weighted_avg,
                'accuracy': accuracy_score(true_classes, np.argmax(weighted_avg, axis=1))
            }
        
        # En iyi ensemble'ı bul
        if len(ensemble_methods) > 0:
            best_ensemble = max(ensemble_methods.keys(), 
                               key=lambda x: ensemble_methods[x]['accuracy'])
            
            print(f"\n🏆 Ensemble Sonuçları:")
            for method, result in ensemble_methods.items():
                marker = "🥇" if method == best_ensemble else "  "
                print(f"{marker} {method}: {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)")
        else:
            best_ensemble = "None"
        
        return ensemble_methods, best_ensemble
    
    def save_models_safe(self):
        """Güvenli model kaydetme"""
        print("\n💾 Güvenli Model Kaydetme...")
        
        if len(self.models) == 0:
            print("❌ Kaydedilecek model bulunamadı!")
            return
        
        for model_name, model in self.models.items():
            try:
                print(f"\n📦 {model_name} kaydediliyor...")
                
                # Keras format
                keras_path = f'{self.results_dir}/models/keras/{model_name}.keras'
                model.save(keras_path)
                keras_size = os.path.getsize(keras_path) / (1024*1024)
                print(f"✅ Keras: {keras_size:.1f} MB")
                
                # SavedModel format
                try:
                    savedmodel_path = f'{self.results_dir}/models/savedmodel/{model_name}'
                    model.export(savedmodel_path)
                    print(f"✅ SavedModel: Kaydedildi")
                    
                    # TensorFlow Lite
                    try:
                        converter = tf.lite.TFLiteConverter.from_saved_model(savedmodel_path)
                        converter.optimizations = [tf.lite.Optimize.DEFAULT]
                        
                        tflite_model = converter.convert()
                        tflite_path = f'{self.results_dir}/models/tflite/{model_name}.tflite'
                        with open(tflite_path, 'wb') as f:
                            f.write(tflite_model)
                        
                        tflite_size = os.path.getsize(tflite_path) / (1024*1024)
                        print(f"✅ TFLite: {tflite_size:.1f} MB")
                        
                        # Quantized TFLite
                        try:
                            converter = tf.lite.TFLiteConverter.from_saved_model(savedmodel_path)
                            converter.optimizations = [tf.lite.Optimize.DEFAULT]
                            converter.representative_dataset = self._representative_dataset
                            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                            converter.inference_input_type = tf.uint8
                            converter.inference_output_type = tf.uint8
                            
                            quantized_model = converter.convert()
                            quantized_path = f'{self.results_dir}/models/tflite/{model_name}_quantized.tflite'
                            with open(quantized_path, 'wb') as f:
                                f.write(quantized_model)
                            
                            quantized_size = os.path.getsize(quantized_path) / (1024*1024)
                            print(f"✅ Quantized TFLite: {quantized_size:.1f} MB")
                            
                        except Exception as e:
                            print(f"⚠️ Quantized TFLite oluşturulamadı: {str(e)[:50]}...")
                        
                    except Exception as e:
                        print(f"⚠️ TFLite oluşturulamadı: {str(e)[:50]}...")
                    
                except Exception as e:
                    print(f"⚠️ SavedModel oluşturulamadı: {str(e)[:50]}...")
                
            except Exception as e:
                print(f"❌ {model_name} kaydedilirken hata: {str(e)[:50]}...")
    
    def _representative_dataset(self):
        """Representative dataset for quantization"""
        for _ in range(100):
            data = np.random.random((1, *self.img_size, 3)).astype(np.float32)
            yield [data]
    
    def create_comprehensive_plots(self, results, ensemble_results):
        """Kapsamlı görselleştirme"""
        print("\n📈 Kapsamlı Görselleştirmeler...")
        
        if len(results) == 0:
            print("❌ Görselleştirme için model bulunamadı!")
            return
        
        # Ana figür
        fig = plt.figure(figsize=(20, 15))
        
        # 1. Model Performans Karşılaştırması
        plt.subplot(3, 4, 1)
        model_names = list(results.keys())
        normal_accs = [results[name]['accuracy'] for name in model_names]
        tta_accs = [results[name]['tta_accuracy'] for name in model_names]
        
        x = np.arange(len(model_names))
        width = 0.35
        
        bars1 = plt.bar(x - width/2, normal_accs, width, label='Normal', alpha=0.8)
        bars2 = plt.bar(x + width/2, tta_accs, width, label='TTA', alpha=0.8)
        
        plt.xlabel('Modeller')
        plt.ylabel('Doğruluk')
        plt.title('Model Performans Karşılaştırması')
        plt.xticks(x, [name.replace('Optimized', '') for name in model_names], rotation=45)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 2. Ensemble Karşılaştırması (varsa)
        if len(ensemble_results) > 0:
            plt.subplot(3, 4, 2)
            ensemble_names = list(ensemble_results.keys())
            ensemble_accs = [ensemble_results[name]['accuracy'] for name in ensemble_names]
            
            bars = plt.bar(ensemble_names, ensemble_accs, color=['skyblue', 'lightgreen'])
            plt.xlabel('Ensemble Yöntemleri')
            plt.ylabel('Doğruluk')
            plt.title('Ensemble Performans')
            plt.xticks(rotation=45)
            plt.grid(True, alpha=0.3)
        
        # 3-5. Eğitim Geçmişi
        subplot_idx = 3
        for model_name, history in self.histories.items():
            if subplot_idx > 5:
                break
            
            plt.subplot(3, 4, subplot_idx)
            plt.plot(history.history['accuracy'], label='Eğitim', linewidth=2)
            plt.plot(history.history['val_accuracy'], label='Validasyon', linewidth=2)
            plt.xlabel('Epoch')
            plt.ylabel('Doğruluk')
            plt.title(f'{model_name.replace("Optimized", "")} Doğruluk')
            plt.legend()
            plt.grid(True, alpha=0.3)
            subplot_idx += 1
        
        # 6-8. Loss Grafikleri
        for model_name, history in self.histories.items():
            if subplot_idx > 8:
                break
            
            plt.subplot(3, 4, subplot_idx)
            plt.plot(history.history['loss'], label='Eğitim', linewidth=2)
            plt.plot(history.history['val_loss'], label='Validasyon', linewidth=2)
            plt.xlabel('Epoch')
            plt.ylabel('Kayıp')
            plt.title(f'{model_name.replace("Optimized", "")} Kayıp')
            plt.legend()
            plt.grid(True, alpha=0.3)
            subplot_idx += 1
        
        # 9. En İyi Modelin Confusion Matrix
        if len(results) > 0:
            best_model_name = max(results.keys(), key=lambda x: results[x]['tta_accuracy'])
            best_result = results[best_model_name]
            
            plt.subplot(3, 4, 9)
            cm = confusion_matrix(best_result['true_classes'], 
                                 np.argmax(best_result['tta_predictions'], axis=1))
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=self.class_names, yticklabels=self.class_names)
            plt.title(f'{best_model_name.replace("Optimized", "")} Confusion Matrix')
            plt.ylabel('Gerçek')
            plt.xlabel('Tahmin')
        
        # 10. ROC Curves
        if len(results) > 0:
            plt.subplot(3, 4, 10)
            colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
            
            for i, (model_name, result) in enumerate(results.items()):
                try:
                    fpr, tpr, _ = roc_curve(result['true_classes'], 
                                           result['tta_predictions'][:, 1])
                    auc_score = auc(fpr, tpr)
                    plt.plot(fpr, tpr, color=colors[i], linewidth=2,
                            label=f'{model_name.replace("Optimized", "")} (AUC: {auc_score:.3f})')
                except:
                    continue
            
            plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Eğrileri')
            plt.legend(fontsize=8)
            plt.grid(True, alpha=0.3)
        
        # 11. Model Boyutları
        if len(self.models) > 0:
            plt.subplot(3, 4, 11)
            model_sizes = []
            for model_name in self.models.keys():
                try:
                    size = os.path.getsize(f'{self.results_dir}/models/keras/{model_name}.keras') / (1024*1024)
                    model_sizes.append(size)
                except:
                    model_sizes.append(0)
            
            bars = plt.bar([name.replace('Optimized', '') for name in self.models.keys()], 
                          model_sizes, color=['skyblue', 'lightgreen', 'lightcoral'])
            plt.xlabel('Modeller')
            plt.ylabel('Boyut (MB)')
            plt.title('Model Boyutları')
            plt.xticks(rotation=45)
            plt.grid(True, alpha=0.3)
        
        # 12. TTA İyileştirme
        if len(results) > 0:
            plt.subplot(3, 4, 12)
            improvements = [(results[name]['tta_accuracy'] - results[name]['accuracy']) * 100 
                           for name in results.keys()]
            
            colors = ['green' if imp > 0 else 'red' for imp in improvements]
            bars = plt.bar([name.replace('Optimized', '') for name in results.keys()], 
                          improvements, color=colors, alpha=0.7)
            
            plt.xlabel('Modeller')
            plt.ylabel('İyileştirme (%)')
            plt.title('TTA İyileştirmesi')
            plt.xticks(rotation=45)
            plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/plots/comprehensive_analysis.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_final_report(self, results, ensemble_results, dataset_analysis):
        """Final rapor"""
        print("\n📄 Final Rapor Oluşturuluyor...")
        
        # En iyi sonuçları bul
        if len(results) > 0:
            best_single_model = max(results.keys(), key=lambda x: results[x]['tta_accuracy'])
            best_single_accuracy = results[best_single_model]['tta_accuracy']
        else:
            best_single_model = "None"
            best_single_accuracy = 0.0
        
        if len(ensemble_results) > 0:
            best_ensemble_method = max(ensemble_results.keys(), 
                                     key=lambda x: ensemble_results[x]['accuracy'])
            best_ensemble_accuracy = ensemble_results[best_ensemble_method]['accuracy']
        else:
            best_ensemble_method = "None"
            best_ensemble_accuracy = 0.0
        
        report = f"""
🌱 FINAL SNAKE PLANT HASTALIK TESPİT SİSTEMİ RAPORU
{'='*70}

📅 Eğitim Tarihi: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
📁 Sonuçlar Klasörü: {self.results_dir}

📊 VERİ SETİ ANALİZİ:
{'-'*40}
"""
        
        total_images = 0
        for split, classes in dataset_analysis.items():
            total_images += sum(classes.values())
            report += f"{split.upper()}:\n"
            for class_name, count in classes.items():
                report += f"  • {class_name}: {count} görsel\n"
            report += "\n"
        
        report += f"📊 Toplam Görsel: {total_images}\n\n"
        
        report += f"""
🏗️ MODEL PERFORMANSLARI:
{'-'*40}
"""
        
        if len(results) > 0:
            for model_name, result in results.items():
                try:
                    model_size = os.path.getsize(f'{self.results_dir}/models/keras/{model_name}.keras') / (1024*1024)
                except:
                    model_size = 0
                
                report += f"🔹 {model_name}:\n"
                report += f"   📊 Normal Doğruluk: {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)\n"
                report += f"   🚀 TTA Doğruluk: {result['tta_accuracy']:.4f} ({result['tta_accuracy']*100:.2f}%)\n"
                report += f"   📈 İyileştirme: +{(result['tta_accuracy'] - result['accuracy'])*100:.2f}%\n"
                report += f"   💾 Model Boyutu: {model_size:.1f} MB\n\n"
        else:
            report += "❌ Başarılı model bulunamadı\n\n"
        
        if len(ensemble_results) > 0:
            report += f"""
🔗 ENSEMBLE SONUÇLARI:
{'-'*40}
"""
            for method, result in ensemble_results.items():
                marker = "🏆" if method == best_ensemble_method else "  "
                report += f"{marker} {method}: {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)\n"
            report += "\n"
        
        report += f"""
🏆 EN İYİ SONUÇLAR:
{'-'*40}
🥇 En İyi Tekil Model: {best_single_model}
   📊 Doğruluk: {best_single_accuracy:.4f} ({best_single_accuracy*100:.2f}%)

🥇 En İyi Ensemble: {best_ensemble_method}
   📊 Doğruluk: {best_ensemble_accuracy:.4f} ({best_ensemble_accuracy*100:.2f}%)

📱 MOBİL UYGULAMA İÇİN:
{'-'*40}
• Önerilen Model: {best_single_model}_quantized.tflite
• Doğruluk Oranı: {best_single_accuracy*100:.1f}%
• Kullanım: TensorFlow Lite Interpreter

🎉 SONUÇ:
{'-'*40}
Snake Plant hastalık tespit sistemi başarıyla tamamlandı!
Sınırlı veri seti ile {max(best_single_accuracy, best_ensemble_accuracy)*100:.1f}% doğruluk elde edildi.
Mobil uygulama entegrasyonu için hazır durumda.
"""
        
        # Raporu kaydet
        with open(f'{self.results_dir}/reports/final_report.txt', 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(report)
        print(f"✅ Final rapor kaydedildi: {self.results_dir}/reports/")
        
        return report

def main():
    """Ana eğitim fonksiyonu"""
    print("🚀 FINAL SNAKE PLANT HASTALIK TESPİT SİSTEMİ")
    print("="*60)
    print("🎯 Hedef: Stabil ve güvenilir hastalık tespiti")
    print("🔧 Teknik: Optimize edilmiş modeller + Güvenli eğitim")
    print("📱 Çıktı: Mobil uygulama için hazır modeller")
    print("="*60)
    
    # Süre tahmini
    print("\n⏱️ SÜRE TAHMİNİ (CPU):")
    print("- Veri analizi: ~2-3 dakika")
    print("- 3 Model eğitimi: ~45-75 dakika")
    print("- Değerlendirme: ~10-15 dakika")
    print("- Görselleştirme: ~5-8 dakika")
    print("- Model kaydetme: ~8-12 dakika")
    print("- TOPLAM TAHMİNİ SÜRE: ~70-115 dakika")
    print("\n" + "="*60)
    
    # Sistem başlat
    detector = FinalSnakePlantDetector(
        dataset_path="dataset_split",
        img_size=(224, 224),
        batch_size=16
    )
    
    # Veri seti analizi
    dataset_analysis = detector.analyze_dataset()
    
    # Optimize edilmiş veri generatörleri
    train_gen, val_gen, test_gen, tta_gen = detector.create_optimized_generators()
    
    # Güvenli model eğitimi
    success = detector.train_all_models_safe(train_gen, val_gen, epochs=50)
    
    if not success:
        print("❌ Hiçbir model başarıyla eğitilemedi!")
        return
    
    # Güvenli değerlendirme
    results = detector.evaluate_models_safe(test_gen, tta_gen)
    
    # Güvenli ensemble
    ensemble_results, best_ensemble = detector.create_safe_ensemble(results)
    
    # Güvenli model kaydetme
    detector.save_models_safe()
    
    # Görselleştirmeler
    detector.create_comprehensive_plots(results, ensemble_results)
    
    # Final rapor
    detector.generate_final_report(results, ensemble_results, dataset_analysis)
    
    # Final özet
    if len(results) > 0:
        best_single = max(results.keys(), key=lambda x: results[x]['tta_accuracy'])
        best_single_acc = results[best_single]['tta_accuracy']
        
        print("\n" + "🎉" * 20)
        print("FINAL EĞİTİM SİSTEMİ BAŞARIYLA TAMAMLANDI!")
        print("🎉" * 20)
        print(f"\n🏆 EN İYİ SONUÇ:")
        print(f"   🥇 Model: {best_single}")
        print(f"   📊 Doğruluk: {best_single_acc*100:.2f}%")
        print(f"\n📁 Sonuçlar: {detector.results_dir}")
        print(f"📱 Mobil için: {best_single}_quantized.tflite")
        print("\n🚀 Mobil uygulama entegrasyonu için hazır!")
    else:
        print("\n❌ Eğitim başarısız oldu. Veri setini kontrol edin.")

if __name__ == "__main__":
    main()