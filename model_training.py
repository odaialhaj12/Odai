import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import json
import os
import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import joblib
import seaborn as sns

class GestureModelTrainer:
    def __init__(self, data_path="data/raw", model_path="models"):
        self.data_path = data_path
        self.model_path = model_path
        self.model = None
        self.label_encoder = LabelEncoder()
        
        os.makedirs(model_path, exist_ok=True)
    
    def load_data(self):
        """تحميل البيانات من ملفات JSON"""
        data_files = glob.glob(os.path.join(self.data_path, "*.json"))
        
        if not data_files:
            raise ValueError("❌ لم يتم العثور على ملفات بيانات!")
        
        X = []  # المعالم
        y = []  # التصنيفات
        
        print("📂 جاري تحميل البيانات...")
        
        for file_path in data_files:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            for item in data:
                landmarks = np.array(item['landmarks'])
                gesture = item['gesture']
                
                X.append(landmarks)
                y.append(gesture)
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"✅ تم تحميل {len(X)} عينة من {len(set(y))} حركة مختلفة")
        
        return X, y
    
    def preprocess_data(self, X, y):
        """معالجة البيانات وتحضيرها للتدريب"""
        # ترميز التصنيفات
        y_encoded = self.label_encoder.fit_transform(y)
        
        # تقسيم البيانات
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        # تحجيم البيانات
        X_train = X_train.astype('float32')
        X_test = X_test.astype('float32')
        
        print(f"📊 توزيع البيانات:")
        print(f"   - التدريب: {X_train.shape[0]} عينة")
        print(f"   - الاختبار: {X_test.shape[0]} عينة")
        print(f"   - عدد الحركات: {len(self.label_encoder.classes_)}")
        
        return X_train, X_test, y_train, y_test
    
    def build_model(self, input_shape, num_classes):
        """بناء نموذج التعلم العميق"""
        model = keras.Sequential([
            layers.Input(shape=input_shape),
            
            # الطبقات الكثيفة
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.2),
            
            # طبقة الإخراج
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(self, epochs=100, batch_size=32):
        """تدريب النموذج"""
        # تحميل البيانات
        X, y = self.load_data()
        
        # معالجة البيانات
        X_train, X_test, y_train, y_test = self.preprocess_data(X, y)
        
        # بناء النموذج
        self.model = self.build_model(X_train.shape[1:], len(self.label_encoder.classes_))
        
        print("🧠 بناء النموذج:")
        self.model.summary()
        
        # callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                patience=15, 
                restore_best_weights=True,
                monitor='val_accuracy'
            ),
            keras.callbacks.ReduceLROnPlateau(
                factor=0.5, 
                patience=10,
                min_lr=1e-7
            ),
            keras.callbacks.ModelCheckpoint(
                os.path.join(self.model_path, 'best_model.h5'),
                save_best_only=True,
                monitor='val_accuracy'
            )
        ]
        
        print("🚀 بدء التدريب...")
        
        # التدريب
        history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_test, y_test),
            callbacks=callbacks,
            verbose=1
        )
        
        # تقييم النموذج
        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        print(f"\n🎯 دقة النموذج على بيانات الاختبار: {test_accuracy:.4f}")
        
        # حفظ النموذج والبيانات
        self.save_model()
        
        # عرض الرسوم البيانية
        self.plot_training_history(history)
        
        # تقرير التصنيف
        self.generate_classification_report(X_test, y_test)
        
        return history
    
    def save_model(self):
        """حفظ النموذج والبيانات"""
        # حفظ النموذج
        self.model.save(os.path.join(self.model_path, 'gesture_model.h5'))
        
        # حفظ LabelEncoder
        joblib.dump(self.label_encoder, os.path.join(self.model_path, 'label_encoder.pkl'))
        
        # حفظ معلومات النموذج
        model_info = {
            'input_shape': self.model.input_shape[1:],
            'num_classes': len(self.label_encoder.classes_),
            'classes': self.label_encoder.classes_.tolist()
        }
        
        with open(os.path.join(self.model_path, 'model_info.json'), 'w', encoding='utf-8') as f:
            json.dump(model_info, f, ensure_ascii=False, indent=2)
        
        print("💾 تم حفظ النموذج والبيانات بنجاح!")
    
    def plot_training_history(self, history):
        """رسم بياني لسير التدريب"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # رسم دقة التدريب
        ax1.plot(history.history['accuracy'], label='دقة التدريب')
        ax1.plot(history.history['val_accuracy'], label='دقة التحقق')
        ax1.set_title('دقة النموذج')
        ax1.set_xlabel('الدورة')
        ax1.set_ylabel('الدقة')
        ax1.legend()
        ax1.grid(True)
        
        # رسم فقدان التدريب
        ax2.plot(history.history['loss'], label='فقدان التدريب')
        ax2.plot(history.history['val_loss'], label='فقدان التحقق')
        ax2.set_title('فقدان النموذج')
        ax2.set_xlabel('الدورة')
        ax2.set_ylabel('الفقدان')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.model_path, 'training_history.png'))
        plt.show()
    
    def generate_classification_report(self, X_test, y_test):
        """إنشاء تقرير التصنيف"""
        y_pred = self.model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        print("\n📊 تقرير التصنيف:")
        print(classification_report(y_test, y_pred_classes, 
                                  target_names=self.label_encoder.classes_))
        
        # مصفوفة الارتباك
        cm = confusion_matrix(y_test, y_pred_classes)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.label_encoder.classes_,
                   yticklabels=self.label_encoder.classes_)
        plt.title('مصفوفة الارتباك')
        plt.xlabel('التنبؤ')
        plt.ylabel('الحقيقة')
        plt.tight_layout()
        plt.savefig(os.path.join(self.model_path, 'confusion_matrix.png'))
        plt.show()

if __name__ == "__main__":
    trainer = GestureModelTrainer()
    trainer.train(epochs=100)