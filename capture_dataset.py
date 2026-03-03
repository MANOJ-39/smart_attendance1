import cv2
import os

student_name = input("Enter student name: ")

dataset_path = os.path.join("dataset", student_name)
os.makedirs(dataset_path, exist_ok=True)

cap = cv2.VideoCapture(0)

count = 0

print("Press SPACE to capture image")
print("Press Q to quit")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera not working")
        break

    cv2.imshow("Capture Dataset", frame)

    key = cv2.waitKey(1)

    if key == ord(" "):
        img_path = os.path.join(dataset_path, f"{count}.jpg")
        cv2.imwrite(img_path, frame)
        print(f"Image {count} saved")
        count += 1

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
