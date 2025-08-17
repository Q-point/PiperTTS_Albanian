#!/usr/bin/env python3
"""
CSV generation script for Albanian voice training.
Creates metadata CSV file from audio files and transcriptions.
"""

import os
import sys
import argparse
import csv
from pathlib import Path
import json

def load_transcriptions(transcriptions_dir):
    """Load transcriptions from directory."""
    transcriptions = {}
    transcriptions_path = Path(transcriptions_dir)
    
    # Try to load from JSON file first
    json_file = transcriptions_path / "transcriptions.json"
    if json_file.exists():
        with open(json_file, 'r', encoding='utf-8') as f:
            transcriptions = json.load(f)
        print(f"Loaded {len(transcriptions)} transcriptions from JSON file")
        return transcriptions
    
    # Load from individual text files
    txt_files = list(transcriptions_path.glob("*.txt"))
    for txt_file in txt_files:
        try:
            with open(txt_file, 'r', encoding='utf-8') as f:
                transcription = f.read().strip()
            transcriptions[txt_file.stem] = transcription
        except Exception as e:
            print(f"Error reading {txt_file}: {e}")
    
    print(f"Loaded {len(transcriptions)} transcriptions from text files")
    return transcriptions

def create_csv_metadata(audio_dir, transcriptions_dir, output_file):
    """Create CSV metadata file for training."""
    audio_path = Path(audio_dir)
    transcriptions_path = Path(transcriptions_dir)
    output_path = Path(output_file)
    
    # Load transcriptions
    transcriptions = load_transcriptions(transcriptions_dir)
    
    if not transcriptions:
        print("No transcriptions found!")
        return False
    
    # Get audio files
    audio_files = list(audio_path.glob("*.wav"))
    
    if not audio_files:
        print("No audio files found!")
        return False
    
    print(f"Found {len(audio_files)} audio files")
    
    # Create CSV file
    successful = 0
    failed = 0
    
    with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile, delimiter='|')
        
        for audio_file in audio_files:
            audio_name = audio_file.stem
            
            if audio_name in transcriptions:
                transcription = transcriptions[audio_name]
                writer.writerow([f"{audio_name}.wav", transcription])
                successful += 1
            else:
                print(f"Warning: No transcription found for {audio_name}")
                failed += 1
    
    print(f"CSV generation complete: {successful} entries, {failed} missing transcriptions")
    print(f"CSV file saved to: {output_path}")
    
    return successful > 0

def validate_csv(csv_file):
    """Validate the generated CSV file."""
    csv_path = Path(csv_file)
    
    if not csv_path.exists():
        print("CSV file does not exist!")
        return False
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    print(f"CSV file contains {len(lines)} lines")
    
    # Check first few lines
    for i, line in enumerate(lines[:5]):
        parts = line.strip().split('|')
        if len(parts) != 2:
            print(f"Warning: Line {i+1} has {len(parts)} parts instead of 2")
        else:
            audio_file, transcription = parts
            print(f"Line {i+1}: {audio_file} -> {transcription[:50]}...")
    
    return True

def main():
    parser = argparse.ArgumentParser(description="Create CSV metadata file for Albanian voice training")
    parser.add_argument("--audio-dir", default="data/processed_audio",
                       help="Directory containing processed audio files")
    parser.add_argument("--transcriptions-dir", default="data/transcriptions",
                       help="Directory containing transcriptions")
    parser.add_argument("--output-file", default="data/metadata.csv",
                       help="Output CSV file path")
    parser.add_argument("--validate", action="store_true",
                       help="Validate the generated CSV file")
    
    args = parser.parse_args()
    
    # Convert to Path objects
    audio_dir = Path(args.audio_dir)
    transcriptions_dir = Path(args.transcriptions_dir)
    output_file = Path(args.output_file)
    
    # Check if directories exist
    if not audio_dir.exists():
        print(f"Audio directory {audio_dir} does not exist")
        sys.exit(1)
    
    if not transcriptions_dir.exists():
        print(f"Transcriptions directory {transcriptions_dir} does not exist")
        sys.exit(1)
    
    print(f"Creating CSV metadata from {audio_dir} and {transcriptions_dir}")
    print(f"Output file: {output_file}")
    
    # Create output directory if needed
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Generate CSV
    if create_csv_metadata(audio_dir, transcriptions_dir, output_file):
        print("CSV generation successful!")
        
        if args.validate:
            validate_csv(output_file)
    else:
        print("CSV generation failed!")
        sys.exit(1)

if __name__ == "__main__":
    main() 