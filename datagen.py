import cv2
import mediapipe as mp
import numpy as np
import csv

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

# Initialize video capture
videopath = ('video/Happy/Happy (1).mp4')
cap = cv2.VideoCapture(videopath)  # Use 0 for webcam or provide video path

class_name = 'Happy'
# "Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"

# Create column headers for CSV
Columns = ['Class']
for val in range(1, 468 + 1):
    Columns += ['x{}'.format(val), 'y{}'.format(val)]

with open('Data/data4.csv', 'w', newline='') as f:
    csv_writer = csv.writer(f, delimiter=',')
    csv_writer.writerow(Columns)
while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    # Resize frame
    image = cv2.resize(image, (820, 580))

    # Convert the image to RGB for MediaPipe
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Process the image and find faces
    results = face_mesh.process(image_rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Draw face mesh on the image
            # Extract coordinates and convert to integers (like in the spreadsheet)
            face_data = []
            h, w, c = image.shape
            for landmark in face_landmarks.landmark:
                # Convert normalized coordinates to pixel values (integers)
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                cv2.circle(image, (x, y), 1, (0, 255, 0), -1)  # Màu xanh lá
                # Add to face data
                face_data.append(x)
                face_data.append(y)

            # Prepare data row with class name and coordinates
            data_row = [class_name] + face_data

            # Write to CSV
            with open('Data/data4.csv', 'a', newline='') as f:
                csv_writer = csv.writer(f, delimiter=',')
                csv_writer.writerow(data_row)

    # Display the frame
    cv2.imshow('MediaPipe Face Mesh', image)

    # Break loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()