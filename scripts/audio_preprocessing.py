#!/usr/bin/env python3
"""
Audio preprocessing script for Albanian voice training.
Resamples audio files to 22050 Hz and normalizes them.
"""

import os
import sys
import argparse
from pathlib import Path
import librosa
import soundfile as sf
import numpy as np
from tqdm import tqdm

def resample_audio(input_path, output_path, target_sr=22050):
    """Resample audio file to target sample rate."""
    try:
        # Load audio
        audio, sr = librosa.load(input_path, sr=None)
        
        # Resample if needed
        if sr != target_sr:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        
        # Normalize audio
        audio = librosa.util.normalize(audio)
        
        # Save resampled audio
        sf.write(output_path, audio, target_sr)
        return True
    except Exception as e:
        print(f"Error processing {input_path}: {e}")
        return False

def process_audio_directory(input_dir, output_dir, target_sr=22050):
    """Process all audio files in a directory."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Create output directory if it doesn't exist
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get all audio files
    audio_extensions = ['.wav', '.mp3', '.flac', '.m4a', '.ogg']
    audio_files = []
    
    for ext in audio_extensions:
        audio_files.extend(input_path.glob(f"*{ext}"))
        audio_files.extend(input_path.glob(f"*{ext.upper()}"))
    
    if not audio_files:
        print(f"No audio files found in {input_dir}")
        return
    
    print(f"Found {len(audio_files)} audio files")
    
    # Process each file
    successful = 0
    failed = 0
    
    for audio_file in tqdm(audio_files, desc="Processing audio files"):
        output_file = output_path / f"{audio_file.stem}.wav"
        
        if resample_audio(audio_file, output_file, target_sr):
            successful += 1
        else:
            failed += 1
    
    print(f"Processing complete: {successful} successful, {failed} failed")

def main():
    parser = argparse.ArgumentParser(description="Preprocess audio files for Albanian voice training")
    parser.add_argument("--input-dir", default="data/raw_audio", 
                       help="Input directory containing audio files")
    parser.add_argument("--output-dir", default="data/processed_audio",
                       help="Output directory for processed audio files")
    parser.add_argument("--sample-rate", type=int, default=22050,
                       help="Target sample rate (default: 22050)")
    
    args = parser.parse_args()
    
    # Convert to Path objects
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    
    if not input_dir.exists():
        print(f"Input directory {input_dir} does not exist")
        sys.exit(1)
    
    print(f"Processing audio files from {input_dir} to {output_dir}")
    print(f"Target sample rate: {args.sample_rate} Hz")
    
    process_audio_directory(input_dir, output_dir, args.sample_rate)

if __name__ == "__main__":
    main() 