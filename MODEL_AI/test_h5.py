import tensorflow as tf
import numpy as np
import os
from PIL import Image

# 1. Load the model
# Since it's an .h5 file, we use load_model. 
# It might take 10-20 seconds to load because of the Transformer layers.
model_path = os.path.join('models', 'saba_hybrid_model.h5')
print("Loading model... please wait...")
model = tf.keras.models.load_model(model_path)

# 2. Labels (Must be in alphabetical order as Keras sees folders)
class_names = ['overripe', 'ripe', 'unripe']

# 3. Path to your testing images
test_dir = 'dataset/testing'

print(f"\n{'IMAGE NAME':<25} | {'PREDICTION':<12} | {'CONFIDENCE'}")
print("-" * 55)

# 4. Loop through the folders
for label in class_names:
    folder_path = os.path.join(test_dir, label)
    if not os.path.exists(folder_path):
        continue
        
    for img_name in os.listdir(folder_path)[:5]: # Test 5 images per class
        img_path = os.path.join(folder_path, img_name)
        
        # Preprocess the image exactly like we did in Colab
        img = Image.open(img_path).convert('RGB').resize((224, 224))
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Predict!
        predictions = model.predict(img_array, verbose=0)
        score = np.max(predictions[0])
        result = class_names[np.argmax(predictions[0])]
        
        print(f"{img_name[:25]:<25} | {result:<12} | {score:.2%}")