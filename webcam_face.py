import cv2

# 1. Load the Cascade (same as before)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. Initialize the Webcam
# '0' usually refers to the default built-in webcam.
cap = cv2.VideoCapture(0)

while True:
    # 3. Read the frame from the camera
    # 'ret' is True if the camera is working, 'frame' is the actual image
    ret, frame = cap.read()
    
    if not ret:
        print("Failed to grab frame")
        break

    # 4. Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 5. Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

    # 6. Draw rectangles
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # 7. Show the video frame
    cv2.imshow('Real-Time Face Detection', frame)

    # 8. Quit logic
    # Wait 1ms for a key press. If 'q' is pressed, break the loop.
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 9. Cleanup
cap.release()
cv2.destroyAllWindows()