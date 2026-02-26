import 'package:flutter/material.dart';
import 'package:flutter/foundation.dart' show compute;
import 'package:image_picker/image_picker.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'dart:typed_data';
import 'package:image/image.dart' as img;
import 'dart:io';

void main() => runApp(MaterialApp(
      home: SplashScreen(),
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF2E7D32)),
        fontFamily: 'sans-serif',
      ),
    ));

// Top-level for compute() isolate (keeps UI responsive during decode + pixel work)
(double, Float32List)? _preprocessImage(Uint8List bytes) {
  img.Image? originalImage = img.decodeImage(bytes);
  if (originalImage == null) return null;
  img.Image resized = img.copyResize(originalImage, width: 224, height: 224);
  int bananaPixelCount = 0;
  const int totalPixels = 224 * 224;
  for (var pixel in resized) {
    int r = pixel.r.toInt(), g = pixel.g.toInt(), b = pixel.b.toInt();
    bool isGreen = (g > r && g > b && g > 50);
    bool isYellow = (r > 120 && g > 120 && b < 150);
    bool isBrown = (r > 40 && g > 30 && b < 40 && (r - g).abs() < 25);
    if (isGreen || isYellow || isBrown) bananaPixelCount++;
  }
  double colorScore = (bananaPixelCount / totalPixels) * 100;
  final input = Float32List(224 * 224 * 3);
  int i = 0;
  for (var p in resized) {
    input[i++] = p.r / 255.0;
    input[i++] = p.g / 255.0;
    input[i++] = p.b / 255.0;
  }
  return (colorScore, input);
}

// --- STAGE 1: SPLASH SCREEN ---
class SplashScreen extends StatefulWidget {
  @override
  _SplashScreenState createState() => _SplashScreenState();
}

class _SplashScreenState extends State<SplashScreen> {
  @override
  void initState() {
    super.initState();
    Future.delayed(Duration(seconds: 3), () {
      Navigator.pushReplacement(
          context, MaterialPageRoute(builder: (context) => WelcomeScreen()));
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: Container(
        width: double.infinity,
        decoration: BoxDecoration(
          gradient: LinearGradient(
            colors: [Colors.green[600]!, Colors.green[900]!],
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
          ),
        ),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Container(
              padding: EdgeInsets.all(25),
              decoration: BoxDecoration(
                color: Colors.white12,
                borderRadius: BorderRadius.circular(30),
              ),
              child: Icon(Icons.breakfast_dining, size: 80, color: Colors.yellow[400]),
            ),
            SizedBox(height: 24),
            Text(
              "SABA SCAN",
              style: TextStyle(
                  fontSize: 40, 
                  fontWeight: FontWeight.w900, 
                  color: Colors.white,
                  letterSpacing: 3),
            ),
            Text(
              "PREMIUM CHIP SELECTION",
              style: TextStyle(color: Colors.white60, letterSpacing: 1.5, fontSize: 12),
            ),
            SizedBox(height: 60),
            CircularProgressIndicator(color: Colors.yellow[400], strokeWidth: 3),
          ],
        ),
      ),
    );
  }
}

// --- STAGE 2: WELCOME SCREEN ---
class WelcomeScreen extends StatelessWidget {
  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.white,
      body: Column(
        children: [
          Expanded(
            flex: 6,
            child: Container(
              decoration: BoxDecoration(
                color: Colors.green[700],
                borderRadius: BorderRadius.only(bottomLeft: Radius.circular(100)),
              ),
              child: Center(
                child: Icon(Icons.eco_rounded, size: 160, color: Colors.yellow[400]),
              ),
            ),
          ),
          Expanded(
            flex: 4,
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 40.0),
              child: Column(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  Text(
                    "Farm to Chip.",
                    style: TextStyle(fontSize: 32, fontWeight: FontWeight.bold, color: Colors.green[900]),
                  ),
                  SizedBox(height: 12),
                  Text(
                    "Ensure your Saba bananas are harvested at the peak moment for the best quality chips.",
                    textAlign: TextAlign.center,
                    style: TextStyle(fontSize: 16, color: Colors.grey[700], height: 1.5),
                  ),
                  SizedBox(height: 40),
                  ElevatedButton(
                    onPressed: () {
                      Navigator.pushReplacement(context,
                          MaterialPageRoute(builder: (context) => ScannerScreen()));
                    },
                    style: ElevatedButton.styleFrom(
                      backgroundColor: Colors.green[800],
                      foregroundColor: Colors.white,
                      minimumSize: Size(double.infinity, 60),
                      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(25)),
                      elevation: 8,
                    ),
                    child: Text("OPEN SCANNER", style: TextStyle(fontWeight: FontWeight.bold, fontSize: 16)),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}

// --- STAGE 3: SCANNER SCREEN WITH DUAL-LOGIC ---
class ScannerScreen extends StatefulWidget {
  @override
  _ScannerScreenState createState() => _ScannerScreenState();
}

class _ScannerScreenState extends State<ScannerScreen> {
  Interpreter? _interpreter;
  File? _image;
  String _result = "Loading model...";
  String _confidence = "";
  static const List<String> _labels = ["Overripe", "Ripe", "Unripe"];
  bool _modelReady = false;
  bool _isAnalyzing = false;

  @override
  void initState() {
    super.initState();
    _loadModel();
  }

  @override
  void dispose() {
    _interpreter?.close();
    super.dispose();
  }

  Future<void> _loadModel() async {
    try {
      debugPrint("--- Model load started ---");
      final options = InterpreterOptions();
      options.threads = 4;
      _interpreter = await Interpreter.fromAsset(
        'assets/saba_hybrid.tflite',
        options: options,
      );
      // Log tensor info for debugging
      final inputShape = _interpreter!.getInputTensor(0).shape;
      final outputShape = _interpreter!.getOutputTensor(0).shape;
      debugPrint("Input shape: $inputShape, Output shape: $outputShape");
      debugPrint("Model loaded successfully.");
      if (mounted) {
        setState(() {
          _modelReady = true;
          _result = "Ready to Scan";
        });
      }
    } catch (e, st) {
      debugPrint("Model load error: $e");
      debugPrint("$st");
      if (mounted) {
        setState(() {
          _modelReady = false;
          _result = "Sync Error: Check Console";
        });
      }
    }
  }

  Future<void> _pickImage({required ImageSource source}) async {
    if (!_modelReady || _interpreter == null) return;
    final picker = ImagePicker();
    final pickedFile = await picker.pickImage(source: source);
    if (pickedFile == null) return;
    setState(() {
      _image = File(pickedFile.path);
      _result = "Analyzing...";
      _confidence = "";
      _isAnalyzing = true;
    });
    await _runInference(_image!);
    if (mounted) setState(() => _isAnalyzing = false);
  }

  Future<void> _runInference(File imageFile) async {
    if (_interpreter == null) return;

    final stopwatch = Stopwatch()..start();
    Uint8List bytes = imageFile.readAsBytesSync();
    final resolved = await compute<Uint8List, (double, Float32List)?>(_preprocessImage, bytes);
    final preprocessMs = stopwatch.elapsedMilliseconds;

    if (resolved == null) {
      if (mounted) setState(() {
        _result = "Invalid image";
        _confidence = "Could not decode photo.";
      });
      return;
    }

    double colorScore = resolved.$1;
    Float32List flatInput = resolved.$2;

    // Model expects shape [1, 224, 224, 3]. Pass 4D list so CONV_2D receives 4D input.
    List<List<List<List<double>>>> input4d = List.generate(
      1,
      (_) => List.generate(
        224,
        (y) => List.generate(
          224,
          (x) => [
            flatInput[(y * 224 + x) * 3 + 0],
            flatInput[(y * 224 + x) * 3 + 1],
            flatInput[(y * 224 + x) * 3 + 2],
          ],
        ),
      ),
    );

    final output = List<List<double>>.filled(1, List<double>.filled(3, 0));
    _interpreter!.run(input4d, output);
    stopwatch.stop();
    final inferenceMs = stopwatch.elapsedMilliseconds - preprocessMs;

    int bestIndex = 0;
    double maxScore = output[0][0];
    for (int k = 1; k < 3; k++) {
      if (output[0][k] > maxScore) {
        maxScore = output[0][k];
        bestIndex = k;
      }
    }
    debugPrint("Model ran: preprocess=${preprocessMs}ms, inference=${inferenceMs}ms, class=${_labels[bestIndex]}, conf=${maxScore.toStringAsFixed(2)}");

    if (!mounted) return;
    final totalSec = (preprocessMs + inferenceMs) / 1000.0;
    setState(() {
      if (colorScore > 15 && maxScore > 0.85) {
        _result = _labels[bestIndex].toUpperCase();
        _confidence = "${(maxScore * 100).toStringAsFixed(0)}% certainty • ${totalSec.toStringAsFixed(1)}s";
      } else {
        _result = "NOT RECOGNIZED";
        _confidence = colorScore <= 15
            ? "Invalid environment (color mismatch)"
            : "Low confidence (${(maxScore * 100).toStringAsFixed(0)}%) • ${totalSec.toStringAsFixed(1)}s";
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.green[50],
      appBar: AppBar(
        title: Text("AI INSPECTOR", style: TextStyle(fontWeight: FontWeight.bold)),
        centerTitle: true,
        backgroundColor: Colors.transparent,
        elevation: 0,
        foregroundColor: Colors.green[900],
      ),
      body: Padding(
        padding: const EdgeInsets.all(20.0),
        child: Column(
          children: [
            Expanded(
              child: Container(
                decoration: BoxDecoration(
                  color: Colors.white,
                  borderRadius: BorderRadius.circular(35),
                  border: Border.all(color: Colors.green[200]!, width: 2),
                ),
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(33),
                  child: _image == null
                      ? Center(child: Icon(Icons.center_focus_weak_rounded, size: 70, color: Colors.green[200]))
                      : Image.file(_image!, fit: BoxFit.cover, width: double.infinity),
                ),
              ),
            ),
            SizedBox(height: 25),
            Container(
              padding: EdgeInsets.all(20),
              decoration: BoxDecoration(
                color: Colors.white,
                borderRadius: BorderRadius.circular(25),
                boxShadow: [BoxShadow(color: Colors.black.withOpacity(0.05), blurRadius: 10)],
              ),
              child: Row(
                children: [
                  Icon(Icons.psychology_outlined, color: Colors.green[800], size: 40),
                  SizedBox(width: 20),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Text("DETECTION", style: TextStyle(fontSize: 10, fontWeight: FontWeight.bold, color: Colors.green[700])),
                        Text(_result, style: TextStyle(fontSize: 22, fontWeight: FontWeight.bold, color: Colors.black87), overflow: TextOverflow.ellipsis, maxLines: 2),
                        if (_confidence.isNotEmpty)
                          Text(_confidence, style: TextStyle(fontSize: 13, color: Colors.green[600]), overflow: TextOverflow.ellipsis),
                      ],
                    ),
                  ),
                ],
              ),
            ),
            SizedBox(height: 20),
            Row(
              children: [
                Expanded(
                  child: ElevatedButton.icon(
                    onPressed: (_modelReady && !_isAnalyzing) ? () => _pickImage(source: ImageSource.camera) : null,
                    icon: Icon(Icons.camera_rounded, size: 28),
                    label: Text("CAMERA"),
                    style: ElevatedButton.styleFrom(
                      backgroundColor: Colors.green[800],
                      foregroundColor: Colors.white,
                      minimumSize: Size(double.infinity, 70),
                      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
                    ),
                  ),
                ),
                SizedBox(width: 12),
                Expanded(
                  child: ElevatedButton.icon(
                    onPressed: (_modelReady && !_isAnalyzing) ? () => _pickImage(source: ImageSource.gallery) : null,
                    icon: Icon(Icons.photo_library_rounded, size: 28),
                    label: Text("GALLERY"),
                    style: ElevatedButton.styleFrom(
                      backgroundColor: Colors.green[800],
                      foregroundColor: Colors.white,
                      minimumSize: Size(double.infinity, 70),
                      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
                    ),
                  ),
                ),
              ],
            ),
            if (_isAnalyzing) Padding(padding: EdgeInsets.only(top: 12), child: SizedBox(height: 24, width: 24, child: CircularProgressIndicator(strokeWidth: 2))),
            if (!_modelReady && _result.contains("Sync Error"))
              Padding(
                padding: EdgeInsets.only(top: 12),
                child: TextButton.icon(
                  onPressed: () {
                    setState(() => _result = "Loading model...");
                    _loadModel();
                  },
                  icon: Icon(Icons.refresh, size: 20),
                  label: Text("Retry load model"),
                ),
              ),
          ],
        ),
      ),
    );
  }
}