import face_recognition
import cv2
import numpy as np
import csv
import os
from datetime import datetime

# Initialize camera
video_capture = cv2.VideoCapture(0)

# Path to images
path = "image_folder"

images = []
classNames = []

# Load images automatically
for file in os.listdir(path):
    img = face_recognition.load_image_file(f"{path}/{file}")
    images.append(img)
    classNames.append(os.path.splitext(file)[0])  # filename without .jpg

# Function to encode faces


def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)
    return encodeList


known_face_encodings = findEncodings(images)

print("Encoding Complete")

# Attendance list
students = classNames.copy()

# Create CSV file
now = datetime.now()
current_date = now.strftime("%Y-%m-%d")

f = open(current_date + '.csv', 'w+', newline='')
lnwriter = csv.writer(f)

while True:
    success, frame = video_capture.read()

    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(
        rgb_small_frame, face_locations)

    for encodeFace, faceLoc in zip(face_encodings, face_locations):
        matches = face_recognition.compare_faces(
            known_face_encodings, encodeFace)
        face_distance = face_recognition.face_distance(
            known_face_encodings, encodeFace)

        matchIndex = np.argmin(face_distance)
        name = "Unknown"  # default value
        confidence = 0.0  # default value
        print("Faces detected:", len(face_locations))
        print("Encodings found:", len(face_encodings))
        print("Distances:", face_distance)

        if face_distance[matchIndex] < 0.58:
            name = classNames[matchIndex]

            confidence = round((1 - face_distance[matchIndex]) * 100, 2)
            print(f"{name} - {confidence}%")

            if name in students:
                students.remove(name)
                current_time = datetime.now().strftime("%H:%M:%S")
                lnwriter.writerow([name, current_time])
                f.flush()  # Ensure data is written to file
                print(f"{name} marked present")

        # Draw rectangle
        y1, x2, y2, x1 = faceLoc
        y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        display_text = f"{name} ({confidence}%)" if name != "UNKNOWN" else name
        cv2.putText(frame, name, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
f.close()
