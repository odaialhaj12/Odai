import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from tensorflow import keras
import joblib
import json
import os
import time
from datetime import datetime

class RealTimeGestureDetector:
    def __init__(self, model_path="models"):
        self.model_path = model_path
        
        # تحميل النموذج والبيانات
        self.model = keras.models.load_model(os.path.join(model_path, 'gesture_model.h5'))
        self.label_encoder = joblib.load(os.path.join(model_path, 'label_encoder.pkl'))
        
        with open(os.path.join(model_path, 'model_info.json'), 'r', encoding='utf-8') as f:
            self.model_info = json.load(f)
        
        # إعداد MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # إعداد OpenCV
        self.cap = cv2.VideoCapture(0)
        
        # إعداد سجل الحركات
        self.gesture_history = []
        self.last_gesture = None
        self.gesture_start_time = None
        
        # قاموس الحركات مع الأوامر
        self.gesture_commands = {
            'thumbs_up': {'emoji': '👍', 'action': 'الإعجاب', 'command': 'like'},
            'thumbs_down': {'emoji': '👎', 'action': 'عدم الإعجاب', 'command': 'dislike'},
            'point_up': {'emoji': '👆', 'action': 'التمرير لأعلى', 'command': 'scroll_up'},
            'point_down': {'emoji': '👇', 'action': 'التمرير لأسفل', 'command': 'scroll_down'},
            'fist': {'emoji': '✊', 'action': 'الإغلاق', 'command': 'close'},
            'open_hand': {'emoji': '🖐️', 'action': 'فتح القائمة', 'command': 'open_menu'},
            'victory': {'emoji': '✌️', 'action': 'التالي', 'command': 'next'},
            'ok': {'emoji': '👌', 'action': 'موافقة', 'command': 'confirm'},
            'rock': {'emoji': '🤘', 'action': 'تشغيل الموسيقى', 'command': 'play_music'},
            'call_me': {'emoji': '🤙', 'action': 'الاتصال', 'command': 'call'},
            'stop': {'emoji': '🛑', 'action': 'توقف', 'command': 'stop'},
            'swipe_left': {'emoji': '⬅️', 'action': 'السابق', 'command': 'previous'},
            'swipe_right': {'emoji': '➡️', 'action': 'التالي', 'command': 'next'},
            'pinch': {'emoji': '🤏', 'action': 'تحديد', 'command': 'select'},
            'wave': {'emoji': '👋', 'action': 'الترحيب', 'command': 'greet'}
        }
        
        print("🚀 نظام التعرف على حركات اليد جاهز!")
        print(f"📊 النموذج يدعم {len(self.model_info['classes'])} حركة")
    
    def get_landmark_array(self, landmarks):
        """استخراج معالم اليد كمصفوفة"""
        if not landmarks:
            return None
            
        landmark_array = []
        for landmark in landmarks.landmark:
            landmark_array.extend([landmark.x, landmark.y, landmark.z])
        
        return np.array(landmark_array).reshape(1, -1)
    
    def predict_gesture(self, landmarks):
        """التنبؤ بالحركة"""
        if landmarks is None:
            return None, 0
        
        predictions = self.model.predict(landmarks, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        gesture_name = self.label_encoder.inverse_transform([predicted_class])[0]
        
        return gesture_name, confidence
    
    def execute_command(self, gesture_name):
        """تنفيذ الأمر بناءً على الحركة"""
        if gesture_name in self.gesture_commands:
            command_info = self.gesture_commands[gesture_name]
            print(f"🎯 تنفيذ الأمر: {command_info['emoji']} {command_info['action']}")
            
            # هنا يمكنك إضافة منطق تنفيذ الأوامر
            # مثل التحكم في التطبيقات أو الأجهزة
            
            return command_info
        return None
    
    def draw_landmarks_and_info(self, image, landmarks, gesture_name, confidence):
        """رسم معالم اليد والمعلومات"""
        # رسم معالم اليد
        if landmarks:
            self.mp_draw.draw_landmarks(
                image, landmarks, self.mp_hands.HAND_CONNECTIONS,
                self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                self.mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2)
            )
        
        # معلومات الحركة
        if gesture_name and confidence > 0.7:
            command_info = self.gesture_commands.get(gesture_name, {})
            emoji = command_info.get('emoji', '')
            action = command_info.get('action', '')
            
            # خلفية شفافة للمعلومات
            overlay = image.copy()
            cv2.rectangle(overlay, (10, 10), (400, 150), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
            
            # نص المعلومات
            cv2.putText(image, f"الحركة: {emoji} {action}", 
                       (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(image, f"الثقة: {confidence:.2%}", 
                       (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(image, f"الأمر: {command_info.get('command', '')}", 
                       (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # مؤشر الثقة
            bar_width = 300
            confidence_width = int(bar_width * confidence)
            cv2.rectangle(image, (20, 130), (20 + bar_width, 145), (100, 100, 100), -1)
            cv2.rectangle(image, (20, 130), (20 + confidence_width, 145), (0, 255, 0), -1)
    
    def run(self):
        """تشغيل النظام الرئيسي"""
        print("🎥 بدء التشغيل... اضغط 'q' للخروج")
        
        while self.cap.isOpened():
            success, image = self.cap.read()
            if not success:
                continue
            
            # قلب الصورة
            image = cv2.flip(image, 1)
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # اكتشاف اليد
            results = self.hands.process(rgb_image)
            
            gesture_name = None
            confidence = 0
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # استخراج المعالم
                    landmarks_array = self.get_landmark_array(hand_landmarks)
                    
                    if landmarks_array is not None:
                        # التنبؤ بالحركة
                        gesture_name, confidence = self.predict_gesture(landmarks_array)
                        
                        # تنفيذ الأمر إذا كانت الثقة عالية
                        if confidence > 0.8 and gesture_name != self.last_gesture:
                            self.execute_command(gesture_name)
                            self.last_gesture = gesture_name
                            
                            # تسجيل الحركة
                            self.gesture_history.append({
                                'gesture': gesture_name,
                                'confidence': confidence,
                                'timestamp': datetime.now().isoformat()
                            })
            
            # رسم المعالم والمعلومات
            if results.multi_hand_landmarks:
                self.draw_landmarks_and_info(
                    image, 
                    results.multi_hand_landmarks[0] if results.multi_hand_landmarks else None,
                    gesture_name, 
                    confidence
                )
            
            # عرض إحصائيات
            cv2.putText(image, f"الحركات المسجلة: {len(self.gesture_history)}", 
                       (10, image.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            cv2.imshow('نظام التعرف على حركات اليد - الوقت الحقيقي', image)
            
            # الخروج عند الضغط على 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # تنظيف الموارد
        self.cap.release()
        cv2.destroyAllWindows()
        
        # حفظ سجل الحركات
        self.save_gesture_history()
    
    def save_gesture_history(self):
        """حفظ سجل الحركات"""
        if self.gesture_history:
            filename = f"gesture_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(self.gesture_history, f, ensure_ascii=False, indent=2)
            print(f"💾 تم حفظ سجل {len(self.gesture_history)} حركة في {filename}")

if __name__ == "__main__":
    detector = RealTimeGestureDetector()
    detector.run()