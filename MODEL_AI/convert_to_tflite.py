"""
Export saba_hybrid_model.h5 to TFLite for Flutter (tflite_flutter).
Uses only TFLITE_BUILTINS. Temp files are forced to D:\\tmp to avoid C: disk space issues.

Flutter app uses tflite_flutter 0.12 (no extra org.tensorflow deps) so the plugin's
newer runtime can load this model. If you still see FULLY_CONNECTED v12 error, your
Python may be 3.14+ and TensorFlow 2.10–2.12 have no wheels; use Python 3.10–3.11
in a venv and run: pip install "tensorflow>=2.10,<2.13" then this script.
"""
import os
import sys

# Run everything on D: — temp dir must have space for conversion
d_tmp = os.path.join("D:\\", "tmp")
os.makedirs(d_tmp, exist_ok=True)
os.environ["TEMP"] = d_tmp
os.environ["TMP"] = d_tmp

import tensorflow as tf

v = tf.__version__
if v.startswith("2.1") and len(v) >= 4 and int(v.split(".")[1]) >= 13:
    print("Note: TensorFlow", v, "may produce FULLY_CONNECTED v12. Flutter 0.12 runtime should support it.")

# Prefer D:\Banana_Classification\models; else MODEL_AI\models; else cwd\models
script_dir = os.path.dirname(os.path.abspath(__file__))
candidates = [
    os.path.join("D:\\", "Banana_Classification", "models", "saba_hybrid_model.h5"),
    os.path.join(script_dir, "models", "saba_hybrid_model.h5"),
    os.path.join("models", "saba_hybrid_model.h5"),
]
model_path = None
for p in candidates:
    if os.path.isfile(p):
        model_path = p
        break
if not model_path:
    raise FileNotFoundError("Model not found. Tried: " + ", ".join(candidates))

print("Loading", model_path)
model = tf.keras.models.load_model(model_path, compile=False)

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
converter.optimizations = [tf.lite.Optimize.DEFAULT]

print("Converting... (temp on D:\\tmp)")
tflite_model = converter.convert()

out_dir = os.path.join("D:\\", "banana_app", "assets")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "saba_hybrid.tflite")
with open(out_path, "wb") as f:
    f.write(tflite_model)

print("Exported", out_path)
