import cv2

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

name = input("enter name: ")
roll = input("Roll no.: ")

cap = cv2.VideoCapture(0)
count = 0

while True:
    ret, img = cap.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        cv2.imwrite(f"dataset/{name}_{roll}_{count}.jpg", gray[y:y+h, x:x+w])
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.imshow('Photo le rahe hai - q dabao band karne ke liye', img)
    if cv2.waitKey(1) == ord('q') or count >= 50:
        break

cap.release()
cv2.destroyAllWindows()
print("Ho gaya! 50 photo save ho gayi")