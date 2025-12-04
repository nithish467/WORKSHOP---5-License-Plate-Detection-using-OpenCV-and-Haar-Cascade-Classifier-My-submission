# WORKSHOP---5-License-Plate-Detection-using-OpenCV-and-Haar-Cascade-Classifier-My-submission

## NAME : NITHISHKUMAR S
## REG NO : 212223240109

## Aim : 
To develop a system that automatically detects vehicle license plates in images or video streams using OpenCV and a Haar Cascade Classifier, and to visualize the detected plates by drawing bounding boxes around them.

## Procedure :
1 Set up the environment :

  - Install Python (if not already installed).

  - Install required libraries using pip:

    - opencv-python

    - (Optional) numpy, matplotlib for extra processing/visualization.

2 Collect and prepare input data: 

  - Gather sample images of vehicles with clearly visible license plates or use a webcam/live video feed.

  - Store the test images in a specific folder (e.g., images/).

3 Obtain the Haar Cascade file:

  - Download or use an existing pre-trained Haar Cascade XML file for license plate detection (e.g., haarcascade_russian_plate_number.xml or similar).

  - Place the XML file in your project directory.

4 Import libraries and load the cascade

  - In your Python script, import the necessary modules
```
import cv2

```

## PROGRAM :
```
import cv2
import matplotlib.pyplot as plt
import os
import urllib.request

# -------------------------------------------------------------
# Step 1: Read and display the input image
# -------------------------------------------------------------
image_path = 'group.png'  # <-- Change this to your image filename
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Image not found. Please check the 'image_path' variable.")

plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis('off')
plt.show()

# -------------------------------------------------------------
# Step 2: Convert to grayscale
# -------------------------------------------------------------
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
plt.imshow(gray, cmap='gray')
plt.title("Grayscale Image")
plt.axis('off')
plt.show()

# -------------------------------------------------------------
# Step 3: Preprocessing (optional)
# -------------------------------------------------------------
# Gaussian Blur to reduce noise
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
# Histogram Equalization for better contrast
equalized = cv2.equalizeHist(blurred)

plt.imshow(equalized, cmap='gray')
plt.title("Preprocessed Image (Blur + Equalized)")
plt.axis('off')
plt.show()

# -------------------------------------------------------------
# Step 4: Load or Download Haar Cascade for Face Detection
# -------------------------------------------------------------
cascade_path = 'haarcascade_frontalface_default.xml'

# Auto-download if not present
if not os.path.exists(cascade_path):
    print("Cascade file not found. Downloading...")
    url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
    urllib.request.urlretrieve(url, cascade_path)
    print("Cascade file downloaded successfully!")

# Load classifier
face_cascade = cv2.CascadeClassifier(cascade_path)

# -------------------------------------------------------------
# Step 5: Detect faces using Haar Cascade
# -------------------------------------------------------------
faces = face_cascade.detectMultiScale(
    equalized,          # Preprocessed grayscale image
    scaleFactor=1.1,    # Scaling factor between image pyramid layers
    minNeighbors=5,     # Higher value -> fewer false detections
    minSize=(30, 30)    # Minimum object size
)

print(f"Total Faces Detected: {len(faces)}")

# -------------------------------------------------------------
# Step 6: Draw bounding boxes and save cropped faces
# -------------------------------------------------------------
output = image.copy()
save_dir = "Detected_Faces"
os.makedirs(save_dir, exist_ok=True)

for i, (x, y, w, h) in enumerate(faces):
    cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 3)
    face_crop = image[y:y+h, x:x+w]
    save_path = f"{save_dir}/face_{i+1}.jpg"
    cv2.imwrite(save_path, face_crop)

if len(faces) > 0:
    print(f"{len(faces)} face(s) saved in '{save_dir}' folder.")
else:
    print(" No faces detected. Try adjusting parameters or using a clearer image.")

# -------------------------------------------------------------
# Step 7: Display the final output
# -------------------------------------------------------------
plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
plt.title("Detected Faces")
plt.axis('off')
plt.show()
```

## OUTPUT :
<img width="320" height="409" alt="download" src="https://github.com/user-attachments/assets/a080fc66-0956-47e7-a461-3287ea2a5447" />

<img width="320" height="409" alt="download" src="https://github.com/user-attachments/assets/3860a456-77a9-4f3a-bdd0-34ec991a6721" />

<img width="345" height="409" alt="download" src="https://github.com/user-attachments/assets/11907e1d-b5c2-4e5c-b04c-ebf1dbef6782" />

<img width="320" height="409" alt="download" src="https://github.com/user-attachments/assets/1eaad526-130b-4ed7-973b-be4b21e889c8" />

## RESULT :
Thus, The succesfully worked this License-Plate-Detection-using-OpenCV-and-Haar-Cascade-Classifier.









