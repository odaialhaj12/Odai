import cv2
import mediapipe as mp
import numpy as np
import os
import json
from datetime import datetime

class GestureDataCollector:
    def __init__(self, data_path="data/raw"):
        self.data_path = data_path
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # إنشاء المجلدات إذا لم تكن موجودة
        os.makedirs(data_path, exist_ok=True)
        
        # قائمة الحركات المدعومة
        self.gestures = {
            'thumbs_up': '👍 الإبهام لأعلى',
            'thumbs_down': '👎 الإبهام لأسفل', 
            'point_up': '👆 الإشارة لأعلى',
            'point_down': '👇 الإشارة لأسفل',
            'fist': '✊ القبضة',
            'open_hand': '🖐️ اليد المفتوحة',
            'victory': '✌️ علامة النصر',
            'ok': '👌 علامة الموافقة',
            'rock': '🤘 علامة الروك',
            'call_me': '🤙 اتصل بي',
            'stop': '🛑 توقف',
            'swipe_left': '⬅️ تمرير لليسار',
            'swipe_right': '➡️ تمرير لليمين',
            'pinch': '🤏 الضغط',
            'wave': '👋 التلويح'
        }
        
        self.current_gesture = None
        self.collected_data = []
        
    def get_landmark_array(self, landmarks):
        """تحويل معالم اليد إلى مصفوفة"""
        if not landmarks:
            return None
            
        landmark_array = []
        for landmark in landmarks.landmark:
            landmark_array.extend([landmark.x, landmark.y, landmark.z])
        
        return np.array(landmark_array)
    
    def start_collection(self, gesture_name, samples=500):
        """بدء جمع بيانات لحركة معينة"""
        if gesture_name not in self.gestures:
            print(f"⚠️  الحركة {gesture_name} غير مدعومة")
            return
            
        self.current_gesture = gesture_name
        self.collected_data = []
        
        cap = cv2.VideoCapture(0)
        count = 0
        
        print(f"🎥 بدء جمع بيانات لحركة: {self.gestures[gesture_name]}")
        print("اضغط على 's' لحفظ البيانات، 'q' للخروج")
        
        while cap.isOpened() and count < samples:
            success, image = cap.read()
            if not success:
                continue
                
            # قلب الصورة أفقيًا
            image = cv2.flip(image, 1)
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # معالجة الصورة لاكتشاف اليد
            results = self.hands.process(rgb_image)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # رسم معالم اليد
                    self.mp_draw.draw_landmarks(
                        image, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                    
                    # استخراج المعالم
                    landmarks = self.get_landmark_array(hand_landmarks)
                    if landmarks is not None:
                        self.collected_data.append({
                            'gesture': gesture_name,
                            'landmarks': landmarks.tolist(),
                            'timestamp': datetime.now().isoformat()
                        })
                        count += 1
            
            # عرض المعلومات
            cv2.putText(image, f"الحركة: {self.gestures[gesture_name]}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(image, f"العينات: {count}/{samples}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(image, "اضغط 's' لحفظ، 'q' للخروج", 
                       (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('جمع بيانات حركات اليد', image)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s') and self.collected_data:
                self.save_data()
                print("💾 تم حفظ البيانات بنجاح!")
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        if self.collected_data:
            self.save_data()
            print(f"💾 تم حفظ {len(self.collected_data)} عينة لحركة {gesture_name}")
    
    def save_data(self):
        """حفظ البيانات المجمعة"""
        if not self.collected_data:
            return
            
        filename = f"{self.current_gesture}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = os.path.join(self.data_path, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.collected_data, f, ensure_ascii=False, indent=2)
    
    def batch_collection(self):
        """واجهة لجمع بيانات لجميع الحركات"""
        print("🚀 نظام جمع بيانات حركات اليد")
        print("=" * 50)
        
        while True:
            print("\n📋 قائمة الحركات المدعومة:")
            for i, (key, value) in enumerate(self.gestures.items(), 1):
                print(f"{i:2d}. {key:15} - {value}")
            
            print("\n0. إنهاء البرنامج")
            
            try:
                choice = input("\n🔢 اختر رقم الحركة (أو اسم الحركة): ")
                
                if choice == '0':
                    break
                
                # البحث عن الحركة بالرقم أو الاسم
                gesture_name = None
                if choice.isdigit():
                    choice_num = int(choice)
                    if 1 <= choice_num <= len(self.gestures):
                        gesture_name = list(self.gestures.keys())[choice_num - 1]
                else:
                    if choice in self.gestures:
                        gesture_name = choice
                
                if gesture_name:
                    samples = input(f"🎯 عدد العينات لـ {self.gestures[gesture_name]} (افتراضي 500): ")
                    samples = int(samples) if samples.isdigit() else 500
                    
                    self.start_collection(gesture_name, samples)
                else:
                    print("❌ اختيار غير صحيح!")
                    
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"❌ خطأ: {e}")

if __name__ == "__main__":
    collector = GestureDataCollector()
    collector.batch_collection()