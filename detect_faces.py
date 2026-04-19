import cv2

# 1. Load the pre-trained face detection model (Haar Cascade)
# OpenCV comes with this built-in!
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. Load your image
# Replace 'test_image.jpg' with the actual name of a photo on your computer
img = cv2.imread('test_image.jpg')

# 3. Convert to grayscale
# Computer vision works faster on black & white images (less data to process)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 4. Detect faces
# scaleFactor=1.1: Reduces image size by 10% each pass to find faces of different sizes
# minNeighbors=5: Higher number = fewer detections but higher quality (less false positives)
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

print(f"Found {len(faces)} faces!")

# 5. Draw rectangles around the faces
for (x, y, w, h) in faces:
    # Arguments: image, start_point, end_point, color (Blue, Green, Red), thickness
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

# 6. Show the result
cv2.imshow('Face Detection', img)

# Wait until a key is pressed to close the window
cv2.waitKey(0)
cv2.destroyAllWindows()