import cv2
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

# โหลดโมเดลตรวจจับอารมณ์บนใบหน้าจาก Hugging Face
model_name = "trpakov/vit-face-expression"
processor = AutoImageProcessor.from_pretrained(model_name)
model = AutoModelForImageClassification.from_pretrained(model_name)

# โหลดตัวตรวจจับใบหน้าของ OpenCV (มีมาให้ในตัวอยู่แล้ว)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# เปิดกล้อง
cap = cv2.VideoCapture(0)

print("กำลังเปิดกล้อง... กด 'q' เพื่อออกจากโปรแกรม")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # แปลงเป็นขาวดำเพื่อใช้หาตำแหน่งใบหน้า
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        # ตัดเฉพาะกรอบใบหน้าและแปลงเป็น RGB
        face_roi = frame[y:y+h, x:x+w]
        rgb_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)

        # เตรียม input สำหรับโมเดล
        inputs = processor(images=rgb_face, return_tensors="pt")

        # ทำการพยากรณ์อารมณ์
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
            top_idx = probs.argmax().item()
            label_name = model.config.id2label[top_idx]
            score = probs[top_idx].item()

        # วาดกรอบและแสดงผลอารมณ์ + ค่าความมั่นใจ
        score_text = f"{label_name}: {score:.2f}"
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            score_text,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    # แสดงผล
    cv2.imshow("Facial Emotion Detection (ViT)", frame)

    # ออกจาก loop หากกด 'q'
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()