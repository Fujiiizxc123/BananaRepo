# TFLite export for banana_app (Flutter)

## Current setup

- **Flutter** uses **tflite_flutter 0.12.1** with **no** extra `org.tensorflow` dependencies in `android/app/build.gradle.kts` (to avoid duplicate class errors). The plugin’s LiteRT runtime should support newer op versions (e.g. FULLY_CONNECTED v12).
- **Conversion** can be done with your existing venv (e.g. `D:\banana_app\MODEL_AI\venv` with TensorFlow 2.15/2.16). No need for TensorFlow 2.10.

## Export .tflite

```powershell
cd D:\banana_app\MODEL_AI
.\venv\Scripts\Activate.ps1
python convert_to_tflite.py
```

The script writes to `D:\banana_app\assets\saba_hybrid.tflite`. Then run the app:

```powershell
cd D:\banana_app
flutter clean
flutter pub get
flutter run
```

## If pip says "No matching distribution" for TensorFlow

That usually means your **Python is 3.14+**. TensorFlow 2.10–2.12 don’t ship wheels for 3.14. You can:

- Use your **existing MODEL_AI venv** (with current TF) and **tflite_flutter 0.12** as above; the app no longer adds extra TFLite deps, so the plugin’s runtime is used and the model should load, or  
- Install **Python 3.10 or 3.11** (e.g. from python.org), create a venv with it: `py -3.10 -m venv venv_tf210`, activate, then `pip install "tensorflow>=2.10,<2.13"` and run `convert_to_tflite.py` to get a .tflite compatible with tflite_flutter 0.11 if you ever switch back.
