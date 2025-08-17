# Albanian Voice Setup for Piper TTS

This folder contains all the necessary files and scripts to add Albanian language support to Piper TTS.

## Overview

The setup includes:
- Voice configuration files
- Audio preprocessing scripts
- Transcription and CSV generation scripts
- Training scripts
- Testing utilities

## Directory Structure

```
albanian_voice_setup/
├── README.md                           # This file
├── config/
│   └── sq_AL-albanian-medium.onnx.json # Voice configuration
├── scripts/
│   ├── audio_preprocessing.py          # Audio resampling and processing
│   ├── transcribe_audio.py             # Whisper transcription script
│   ├── create_csv.py                   # CSV generation from transcriptions
│   ├── train_albanian.py               # Training script
│   └── test_albanian.py                # Testing script
├── data/
│   ├── raw_audio/                      # Place your WAV files here
│   ├── processed_audio/                # Resampled audio files
│   ├── transcriptions/                 # Whisper transcriptions
│   └── metadata.csv                    # Generated CSV file
└── output/
    ├── models/                         # Trained models
    └── checkpoints/                    # Training checkpoints
```

## Prerequisites

1. **Python Dependencies**:
   ```bash
   pip install torch torchaudio transformers librosa soundfile pandas numpy
   ```

2. **espeak-ng**: Install espeak-ng for phonemization
   - Windows: Download from https://github.com/espeak-ng/espeak-ng/releases
   - Linux: `sudo apt-get install espeak-ng`

3. **Whisper**: For transcription
   ```bash
   pip install openai-whisper
   ```

## Step-by-Step Process

### 1. Prepare Audio Files
Place your WAV files in `data/raw_audio/` directory.

### 2. Resample Audio Files
```bash
python scripts/audio_preprocessing.py
```

### 3. Transcribe Audio Files
```bash
python scripts/transcribe_audio.py
```

### 4. Generate CSV Metadata
```bash
python scripts/create_csv.py
```

### 5. Train the Model
```bash
python scripts/train_albanian.py
```

### 6. Test the Model
```bash
python scripts/test_albanian.py
```

## Configuration

The voice configuration is in `config/sq_AL-albanian-medium.onnx.json`. Key settings:

- **espeak_voice**: "sq" (Albanian language code)
- **sample_rate**: 22050 Hz
- **phoneme_type**: "espeak"

## Notes

- Audio files should be high quality, clean recordings
- Transcriptions should be exact matches to the audio content
- Training requires significant computational resources
- Consider using a pre-trained checkpoint for faster training

## Troubleshooting

1. **Audio Quality Issues**: Ensure audio files are clean and properly normalized
2. **Transcription Errors**: Review and correct Whisper transcriptions manually
3. **Training Issues**: Check GPU memory and reduce batch size if needed
4. **espeak-ng Issues**: Verify Albanian voice support with `espeak-ng --voices` 