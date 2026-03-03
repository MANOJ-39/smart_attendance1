import os
import cv2
import face_recognition
import pickle
from PIL import Image
import numpy as np

dataset_path = "dataset"

encodings = []
names = []

print("Starting encoding process...")

for student_name in os.listdir(dataset_path):
    student_folder = os.path.join(dataset_path, student_name)

    if not os.path.isdir(student_folder):
        continue

    print(f"\nProcessing {student_name}...")

    for image_name in os.listdir(student_folder):
        image_path = os.path.join(student_folder, image_name)

        try:
            # Open image using PIL and force RGB
            pil_image = Image.open(image_path).convert("RGB")
            image = np.array(pil_image)

            # Get face encodings
            face_encs = face_recognition.face_encodings(image)

            if len(face_encs) > 0:
                encodings.append(face_encs[0])
                names.append(student_name)
                print(f"Encoded {image_name}")
            else:
                print(f"No face found in {image_name}")

        except Exception as e:
            print(f"Skipping {image_name} due to error: {e}")

# Save encodings
data = {"encodings": encodings, "names": names}

os.makedirs("encodings", exist_ok=True)

with open("encodings/encodings.pkl", "wb") as f:
    pickle.dump(data, f)

print("\nEncodings saved successfully!")
