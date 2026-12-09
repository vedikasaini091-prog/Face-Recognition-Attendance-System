import cv2
import numpy as np
import os
import csv
from datetime import datetime

recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

faces = []
labels = []
label_dict = {}
current_label = 0

for filename in os.listdir('dataset'):
    path = os.path.join('dataset', filename)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    name = filename.split('_')[0]
    if name not in label_dict:
        label_dict[current_label] = name
        current_label += 1
    label = list(label_dict.keys())[list(label_dict.values()).index(name)]
    faces.append(img)
    labels.append(label)

recognizer.train(faces, np.array(labels))
print("Training ho gayi!")

cap = cv2.VideoCapture(0)
already_marked = set()
while True:
    ret, img = cap.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    detected = face_cascade.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in detected:
        face = gray[y:y+h, x:x+w]
        label, confidence = recognizer.predict(face)
        if confidence < 70:
            person_name = label_dict[label]
            cv2.putText(img, person_name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            if person_name not in already_marked:
                already_marked.add(person_name)
                now = datetime.now()
                with open('attendance.csv', 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([person_name, now.strftime("%d-%m-%Y"), now.strftime("%H:%M:%S"), "Present"])
        else:
            cv2.putText(img, "Unknown", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.imshow('Attendance System', img)
    if cv2.waitKey(1) == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
