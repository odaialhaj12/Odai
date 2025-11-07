#!/usr/bin/env python3
"""
النظام الرئيسي للتعرف على حركات اليد
"""

import os
import sys
from data_collector import GestureDataCollector
from model_training import GestureModelTrainer
from gesture_detector import RealTimeGestureDetector
from utils import GestureUtils

def main():
    print("=" * 60)
    print("🚀 نظام التعرف على حركات اليد باستخدام الذكاء الاصطناعي")
    print("=" * 60)
    
    while True:
        print("\n📋 القائمة الرئيسية:")
        print("1. جمع بيانات التدريب")
        print("2. تدريب النموذج")
        print("3. التشغيل في الوقت الحقيقي")
        print("4. معالجة البيانات")
        print("5. الخروج")
        
        choice = input("\n🔢 اختر الخيار: ")
        
        if choice == '1':
            print("\n🎥 وضع جمع البيانات...")
            collector = GestureDataCollector()
            collector.batch_collection()
            
        elif choice == '2':
            print("\n🧠 وضع تدريب النموذج...")
            try:
                trainer = GestureModelTrainer()
                trainer.train(epochs=100)
            except Exception as e:
                print(f"❌ خطأ في التدريب: {e}")
                
        elif choice == '3':
            print("\n🎥 وضع التشغيل في الوقت الحقيقي...")
            try:
                detector = RealTimeGestureDetector()
                detector.run()
            except Exception as e:
                print(f"❌ خطأ في التشغيل: {e}")
                print("⚠️  تأكد من وجود النموذج المدرب في مجلد models/")
                
        elif choice == '4':
            print("\n🛠️  معالجة البيانات...")
            utils = GestureUtils()
            utils.create_gesture_dataset("data/raw", "data/processed")
            
        elif choice == '5':
            print("👋 مع السلامة!")
            break
            
        else:
            print("❌ اختيار غير صحيح!")

if __name__ == "__main__":
    # إنشاء المجلدات الضرورية
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    main()