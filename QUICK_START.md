# Quick Start Guide for Albanian Voice Training

This guide will help you quickly set up and train an Albanian voice for Piper TTS.

## Prerequisites

1. **Python 3.8+** installed
2. **espeak-ng** installed (for phonemization)
3. **Albanian audio files** (WAV format recommended)

## Installation

1. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Install espeak-ng**:
   - **Windows**: Download from https://github.com/espeak-ng/espeak-ng/releases
   - **Linux**: `sudo apt-get install espeak-ng`
   - **macOS**: `brew install espeak-ng`

## Quick Setup

### Step 1: Prepare Your Audio Files

Place your Albanian audio files in `data/raw_audio/`:
```
albanian_voice_setup/
└── data/
    └── raw_audio/
        ├── audio1.wav
        ├── audio2.wav
        └── ...
```

### Step 2: Run the Complete Setup

Run the automated setup script:
```bash
python setup_albanian_voice.py
```

This will:
- ✅ Preprocess audio files (resample to 22050 Hz)
- ✅ Transcribe audio using Whisper
- ✅ Generate CSV metadata
- ✅ Test the setup
- ✅ Train the Albanian voice model

### Step 3: Export the Model

After training completes, export to ONNX format:
```bash
python -m piper.train.export_onnx \
  --checkpoint output/checkpoints/last.ckpt \
  --output-file output/models/sq_AL-albanian-medium.onnx
```

### Step 4: Test Your Voice

Test the trained voice:
```bash
python -m piper --model output/models/sq_AL-albanian-medium.onnx \
  --output_file test_output.wav "Përshëndetje, si jeni?"
```

## Manual Steps (if needed)

If you prefer to run steps manually:

### 1. Audio Preprocessing
```bash
python scripts/audio_preprocessing.py
```

### 2. Transcription
```bash
python scripts/transcribe_audio.py --model base
```

### 3. Generate CSV
```bash
python scripts/create_csv.py --validate
```

### 4. Test Setup
```bash
python scripts/test_albanian.py
```

### 5. Train Model
```bash
python scripts/train_albanian.py --batch-size 16 --max-epochs 1000
```

## Configuration

### Voice Configuration
The voice configuration is in `config/sq_AL-albanian-medium.onnx.json`:
- **espeak_voice**: "sq" (Albanian)
- **sample_rate**: 22050 Hz
- **phoneme_type**: "espeak"

### Training Parameters
- **Batch size**: 16 (adjust based on GPU memory)
- **Max epochs**: 1000
- **Sample rate**: 22050 Hz
- **Accelerator**: auto (CPU/GPU)

## Troubleshooting

### Common Issues

1. **"espeak-ng not found"**
   - Install espeak-ng from the official releases
   - Add to PATH on Windows

2. **"CUDA out of memory"**
   - Reduce batch size: `--batch-size 8`
   - Use CPU: `--accelerator cpu`

3. **"Whisper transcription failed"**
   - Try different Whisper model: `--model small`
   - Check audio file quality

4. **"Training dependencies missing"**
   - Install with: `pip install -r requirements.txt`
   - Install Piper in development mode: `pip install -e .`

### Audio Quality Tips

- Use high-quality recordings (44.1 kHz or higher)
- Clean audio with minimal background noise
- Consistent speaking style and volume
- Clear pronunciation
- 3-10 seconds per audio clip recommended

### Training Tips

- Start with a pre-trained checkpoint for faster training
- Use GPU if available for faster training
- Monitor training logs for convergence
- Validate transcriptions manually if needed

## File Structure

After setup, your directory will look like:
```
albanian_voice_setup/
├── config/
│   └── sq_AL-albanian-medium.onnx.json
├── data/
│   ├── raw_audio/          # Your original audio files
│   ├── processed_audio/     # Resampled audio files
│   ├── transcriptions/      # Whisper transcriptions
│   └── metadata.csv         # Training metadata
├── output/
│   ├── models/              # Exported ONNX models
│   ├── checkpoints/         # Training checkpoints
│   └── cache/               # Training cache
└── scripts/                 # Processing scripts
```

## Next Steps

1. **Improve the voice**: Add more training data
2. **Fine-tune**: Use a pre-trained checkpoint
3. **Share**: Contribute to the Piper voices repository
4. **Integrate**: Use in your applications

## Support

For issues and questions:
- Check the main Piper documentation
- Review the training logs
- Test individual components
- Verify audio and transcription quality 