# Real-time Facial Emotion Detection

## ข้อมูลผู้จัดทำ
- **ชื่อ-นามสกุล:** อภิสิทธิ์ ก้องเวหน
- **รหัสนักศึกษา:** 6714952016

## โมเดล AI ที่ใช้
- **ชื่อโมเดล:** `trpakov/vit-face-expression` (Vision Transformer for Facial Expression Recognition)
- **ลิงก์ที่มา:** https://huggingface.co/trpakov/vit-face-expression

## รายละเอียดการทำงานของแอปพลิเคชัน
แอปพลิเคชันนี้พัฒนาต่อยอดจากแบบฝึกหัดที่ 3 โดยเปลี่ยนจากการตรวจจับเสื้อผ้า (YOLOS) มาเป็นการ **ตรวจจับอารมณ์บนใบหน้าแบบเรียลไทม์ผ่านกล้องเว็บแคม** รองรับ 7 อารมณ์ ได้แก่ `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad` และ `surprise`

**ขั้นตอนการทำงาน:**
1. เปิดรับภาพวิดีโอจากกล้องเว็บแคมด้วย OpenCV
2. ตรวจจับตำแหน่งใบหน้าในเฟรมด้วย Haar Cascade Classifier
3. ตัดภาพเฉพาะบริเวณใบหน้าส่งให้โมเดล Vision Transformer (`trpakov/vit-face-expression`) วิเคราะห์อารมณ์
4. วาดกรอบสี่เหลี่ยมรอบใบหน้าพร้อมแสดงชื่ออารมณ์และค่าความมั่นใจ (Confidence Score)

## วิธีติดตั้งและการรันโปรแกรม (Setup Instructions)

1. สร้าง Virtual Environment และเปิดใช้งาน:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

2. ติดตั้งไลบรารีที่จำเป็น
   ```powershell
   pip install -r requirements.txt

4. รันโปรแกรม
   ```powershell
   python app.py

## รูปภาพผลการทำงาน (Screenshots / Demo)
   <img width="1903" height="1055" alt="Screenshot 2026-12-18 120659" src="https://github.com/user-attachments/assets/fb1f67bf-7868-43a7-bbf5-5d5e8ce8b051" />
