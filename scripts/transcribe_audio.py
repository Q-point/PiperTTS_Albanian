#!/usr/bin/env python3
"""
Audio transcription script using Whisper for Albanian voice training.
Transcribes audio files and saves transcriptions as text files.
"""

import os
import sys
import argparse
import json
from pathlib import Path
import whisper
from tqdm import tqdm

def transcribe_audio_file(audio_path, output_path, model_name="base"):
    """Transcribe a single audio file using Whisper."""
    try:
        # Load Whisper model
        model = whisper.load_model(model_name)
        
        # Transcribe audio
        result = model.transcribe(str(audio_path), language="sq")
        
        # Get transcription text
        transcription = result["text"].strip()
        
        # Save transcription
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(transcription)
        
        return transcription
    except Exception as e:
        print(f"Error transcribing {audio_path}: {e}")
        return None

def transcribe_directory(input_dir, output_dir, model_name="base"):
    """Transcribe all audio files in a directory."""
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
    print(f"Using Whisper model: {model_name}")
    
    # Process each file
    successful = 0
    failed = 0
    transcriptions = {}
    
    for audio_file in tqdm(audio_files, desc="Transcribing audio files"):
        output_file = output_path / f"{audio_file.stem}.txt"
        
        transcription = transcribe_audio_file(audio_file, output_file, model_name)
        
        if transcription:
            transcriptions[audio_file.stem] = transcription
            successful += 1
        else:
            failed += 1
    
    # Save all transcriptions to a JSON file for reference
    json_file = output_path / "transcriptions.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(transcriptions, f, ensure_ascii=False, indent=2)
    
    print(f"Transcription complete: {successful} successful, {failed} failed")
    print(f"Transcriptions saved to {output_dir}")
    print(f"Summary saved to {json_file}")

def main():
    parser = argparse.ArgumentParser(description="Transcribe audio files using Whisper")
    parser.add_argument("--input-dir", default="data/processed_audio", 
                       help="Input directory containing audio files")
    parser.add_argument("--output-dir", default="data/transcriptions",
                       help="Output directory for transcriptions")
    parser.add_argument("--model", default="base",
                       choices=["tiny", "base", "small", "medium", "large"],
                       help="Whisper model size (default: base)")
    
    args = parser.parse_args()
    
    # Convert to Path objects
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    
    if not input_dir.exists():
        print(f"Input directory {input_dir} does not exist")
        sys.exit(1)
    
    print(f"Transcribing audio files from {input_dir} to {output_dir}")
    print(f"Using Whisper model: {args.model}")
    
    transcribe_directory(input_dir, output_dir, args.model)

if __name__ == "__main__":
    main() 