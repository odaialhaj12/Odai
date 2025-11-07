import numpy as np
import cv2
import json
import os
from datetime import datetime

class GestureUtils:
    @staticmethod
    def calculate_angles(landmarks):
        """حساب الزوايا بين الأصابع"""
        if landmarks is None or len(landmarks) < 63:  # 21 نقطة × 3 إحداثيات
            return None
        
        # إعادة تشكيل المعالم
        landmarks = np.array(landmarks).reshape(-1, 3)
        
        angles = []
        
        # زوايا بين الأصابع
        finger_bases = [1, 5, 9, 13, 17]  # قواعد الأصابع
        
        for i in range(len(finger_bases) - 1):
            vec1 = landmarks[finger_bases[i]] - landmarks[0]  # من المعصم إلى قاعدة الإصبع
            vec2 = landmarks[finger_bases[i + 1]] - landmarks[0]
            
            # حساب الزاوية
            cos_angle = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
            angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
            angles.append(np.degrees(angle))
        
        return angles
    
    @staticmethod
    def extract_features(landmarks):
        """استخراج ميزات إضافية من معالم اليد"""
        if landmarks is None:
            return None
        
        landmarks = np.array(landmarks).reshape(-1, 3)
        features = []
        
        # المسافات بين أطراف الأصابع والمعصم
        wrist = landmarks[0]
        finger_tips = [4, 8, 12, 16, 20]  # أطراف الأصابع
        
        for tip in finger_tips:
            distance = np.linalg.norm(landmarks[tip] - wrist)
            features.append(distance)
        
        # الزوايا
        angles = GestureUtils.calculate_angles(landmarks.flatten())
        if angles:
            features.extend(angles)
        
        return np.array(features)
    
    @staticmethod
    def create_gesture_dataset(raw_data_path, processed_data_path):
        """إنشاء مجموعة بيانات منظمة"""
        import glob
        import pandas as pd
        
        os.makedirs(processed_data_path, exist_ok=True)
        
        data_files = glob.glob(os.path.join(raw_data_path, "*.json"))
        all_data = []
        
        for file_path in data_files:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            for item in data:
                landmarks = item['landmarks']
                features = GestureUtils.extract_features(landmarks)
                
                if features is not None:
                    all_data.append({
                        'gesture': item['gesture'],
                        'landmarks': landmarks,
                        'features': features.tolist(),
                        'timestamp': item['timestamp']
                    })
        
        # حفظ البيانات المعالجة
        df = pd.DataFrame(all_data)
        df.to_csv(os.path.join(processed_data_path, 'gesture_dataset.csv'), index=False)
        
        print(f"✅ تم إنشاء مجموعة بيانات تحتوي على {len(df)} عينة")
        
        return df

# اختبار الأدوات
if __name__ == "__main__":
    # مثال على استخدام الأدوات
    utils = GestureUtils()
    
    # بيانات نموذجية للمعالم
    sample_landmarks = np.random.random(63).tolist()
    
    features = utils.extract_features(sample_landmarks)
    angles = utils.calculate_angles(sample_landmarks)
    
    print(f"الميزات المستخرجة: {len(features)} ميزة")
    print(f"الزوايا المحسوبة: {angles}")