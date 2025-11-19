import cv2

# Load the human face Haar cascade
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Check if cascade loaded properly
if face_classifier.empty():
    print("Error: Haar cascade not loaded correctly!")
    exit()

# Load your image
image = cv2.imread(r"D:\Download\happy.jpg")

if image is None:
    print("Error: Image not found or cannot be loaded!")
    exit()

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Detect faces
faces = face_classifier.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

if len(faces) == 0:
    print("No faces found! (Try clearer image or adjust parameters)")
else:
    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.imshow("Detected Face", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
