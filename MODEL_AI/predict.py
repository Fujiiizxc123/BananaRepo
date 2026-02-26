import tensorflow as tf
import numpy as np
import os
from PIL import Image
import sys
import cv2 # You might need to: pip install opencv-python

# 1. Load the model
model_path = os.path.join('models', 'saba_hybrid_model.h5')
model = tf.keras.models.load_model(model_path, compile=False)
class_names = ['overripe', 'ripe', 'unripe']

def is_banana_colored(image_path):
    # Load image in OpenCV to check colors
    img = cv2.imread(image_path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Define ranges for Banana Colors (Yellow, Green, Brown)
    # Yellow/Green range
    lower_banana = np.array([10, 40, 40])
    upper_banana = np.array([90, 255, 255])
    
    mask = cv2.inRange(hsv, lower_banana, upper_banana)
    percent_banana_color = (np.sum(mask > 0) / (img.shape[0] * img.shape[1])) * 100
    return percent_banana_color

def predict_banana(image_path):
    if not os.path.exists(image_path): return

    # --- STEP 1: COLOR CHECK (The "Orange/Living Room" Filter) ---
    color_score = is_banana_colored(image_path)
    
    # --- STEP 2: AI PREDICTION ---
    img = Image.open(image_path).convert('RGB').resize((224, 224))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    predictions = model.predict(img_array, verbose=0)[0]
    idx = np.argmax(predictions)
    confidence = predictions[idx]

    print(f"\n--- Prediction Result ---")
    print(f"Image: {os.path.basename(image_path)}")
    
    # LOGIC: Must have enough banana color AND high AI confidence
    if color_score > 15 and confidence > 0.85:
        print(f"Classification: {class_names[idx].upper()}")
        print(f"Status: VALID SABA BANANA")
    else:
        print(f"Classification: NOT A BANANA")
        print(f"Status: REJECTED (Object does not match Saba features)")
    
    print(f"AI Confidence: {confidence:.2%}")
    print(f"Color Match: {color_score:.2f}%")
    print(f"-------------------------\n")

if __name__ == "__main__":
    # Ensure you: pip install opencv-python
    img_to_test = sys.argv[1] if len(sys.argv) > 1 else 'dataset/testing/unripe/unripe_1.jpg'
    predict_banana(img_to_test)