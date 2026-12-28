## 0.0.6-dev.1

- Add independent Excel XLSX parsing and column statistics, including explicit missing-value handling.
- Add on-device Latin OCR and PDF text extraction with opt-in scanned-page OCR.
- Add local linear-trend and moving-average forecasting with rolling backtest MAE; optional custom float32 TFLite regression.
- Add evidence-based document retrieval with optional in-process local text generator or loopback Ollama.
- Add unified `ai_engine.dart` import, example document lab, usage documentation and tests.
- Existing classification and industrial vision source code is unchanged. PDF compiler compatibility requires Flutter 3.41+, Dart 3.10+, and tflite_flutter 0.12.1. Native OCR dependencies now require Android compile SDK 35 and iOS 15.5. This is a development release pending native validation.

## 0.0.5

- Add optional tensor-derived 8-bit quantization and top-two score margin rejection.
- Add SSD-style postprocessed tensor decoding, class-aware NMS, ROI and optional Hungarian track assignment.
- Add multi-line counting sessions, timestamped crossing history, rates and CSV/JSON exports.
- Add SHA-256 verified HTTPS model artifacts, local version loading, embedding snapshots and feature-model embedding adapter.
- Add classifier warm-up and latency benchmarks; expose quantization and benchmarking in the example.
- Extend the Python classifier trainer with optional blur filtering, EXIF handling, class weights, dataset fingerprints, float16/INT8 export and evaluation plots.
- Add regression tests and a CI workflow. Device validation and release are pending.

## 0.0.4
## 0.0.3
## 0.0.2
## 0.0.1


