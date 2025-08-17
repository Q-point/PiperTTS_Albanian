#!/usr/bin/env python3
"""
Testing script for Albanian voice model.
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
import json

def test_espeak_albanian():
    """Test if espeak-ng supports Albanian."""
    print("Testing espeak-ng Albanian support...")
    
    try:
        # Test Albanian voice
        result = subprocess.run([
            "espeak-ng", "-v", "sq", "--ipa=3", "Përshëndetje"
        ], capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            print("✓ espeak-ng Albanian voice working")
            print(f"Output: {result.stdout.strip()}")
            return True
        else:
            print("✗ espeak-ng Albanian voice not working")
            print(f"Error: {result.stderr}")
            return False
    except Exception as e:
        print(f"✗ Error testing espeak-ng: {e}")
        return False

def test_voice_config(config_path):
    """Test the voice configuration file."""
    print(f"Testing voice configuration: {config_path}")
    
    config_file = Path(config_path)
    if not config_file.exists():
        print(f"✗ Config file {config_path} does not exist")
        return False
    
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        # Check required fields
        required_fields = [
            "audio", "espeak", "inference", "phoneme_type", 
            "phoneme_id_map", "num_symbols", "num_speakers"
        ]
        
        for field in required_fields:
            if field not in config:
                print(f"✗ Missing required field: {field}")
                return False
        
        # Check Albanian voice setting
        if config["espeak"]["voice"] != "sq":
            print(f"✗ Expected espeak voice 'sq', got '{config['espeak']['voice']}'")
            return False
        
        print("✓ Voice configuration is valid")
        return True
        
    except Exception as e:
        print(f"✗ Error reading config file: {e}")
        return False

def test_csv_metadata(csv_path):
    """Test the CSV metadata file."""
    print(f"Testing CSV metadata: {csv_path}")
    
    csv_file = Path(csv_path)
    if not csv_file.exists():
        print(f"✗ CSV file {csv_path} does not exist")
        return False
    
    try:
        with open(csv_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        if not lines:
            print("✗ CSV file is empty")
            return False
        
        print(f"✓ CSV file contains {len(lines)} entries")
        
        # Check first few entries
        for i, line in enumerate(lines[:3]):
            parts = line.strip().split('|')
            if len(parts) != 2:
                print(f"✗ Line {i+1} has {len(parts)} parts instead of 2")
                return False
            
            audio_file, transcription = parts
            print(f"  Entry {i+1}: {audio_file} -> {transcription[:30]}...")
        
        return True
        
    except Exception as e:
        print(f"✗ Error reading CSV file: {e}")
        return False

def test_audio_files(audio_dir):
    """Test if audio files exist and are valid."""
    print(f"Testing audio files in: {audio_dir}")
    
    audio_path = Path(audio_dir)
    if not audio_path.exists():
        print(f"✗ Audio directory {audio_dir} does not exist")
        return False
    
    wav_files = list(audio_path.glob("*.wav"))
    if not wav_files:
        print("✗ No WAV files found")
        return False
    
    print(f"✓ Found {len(wav_files)} WAV files")
    
    # Check first few files
    for i, wav_file in enumerate(wav_files[:3]):
        print(f"  File {i+1}: {wav_file.name}")
    
    return True

def test_piper_import():
    """Test if Piper can be imported."""
    print("Testing Piper import...")
    
    try:
        # Add piper to path
        piper_root = Path("../../")
        sys.path.insert(0, str(piper_root / "src"))
        
        import piper
        print("✓ Piper imported successfully")
        return True
    except ImportError as e:
        print(f"✗ Failed to import Piper: {e}")
        return False

def test_training_environment():
    """Test if training environment is ready."""
    print("Testing training environment...")
    
    try:
        import torch
        import lightning
        import librosa
        import soundfile
        
        print(f"✓ PyTorch {torch.__version__}")
        print(f"✓ Lightning {lightning.__version__}")
        print(f"✓ Librosa {librosa.__version__}")
        print(f"✓ SoundFile {soundfile.__version__}")
        
        return True
    except ImportError as e:
        print(f"✗ Missing training dependency: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Test Albanian voice setup")
    parser.add_argument("--config-path", default="config/sq_AL-albanian-medium.onnx.json",
                       help="Path to voice config file")
    parser.add_argument("--csv-path", default="data/metadata.csv",
                       help="Path to CSV metadata file")
    parser.add_argument("--audio-dir", default="data/processed_audio",
                       help="Directory containing audio files")
    parser.add_argument("--skip-espeak", action="store_true",
                       help="Skip espeak-ng tests")
    
    args = parser.parse_args()
    
    print("=== Albanian Voice Setup Testing ===")
    print()
    
    tests_passed = 0
    tests_failed = 0
    
    # Test espeak-ng Albanian support
    if not args.skip_espeak:
        if test_espeak_albanian():
            tests_passed += 1
        else:
            tests_failed += 1
    else:
        print("Skipping espeak-ng test")
    
    # Test voice configuration
    if test_voice_config(args.config_path):
        tests_passed += 1
    else:
        tests_failed += 1
    
    # Test CSV metadata
    if test_csv_metadata(args.csv_path):
        tests_passed += 1
    else:
        tests_failed += 1
    
    # Test audio files
    if test_audio_files(args.audio_dir):
        tests_passed += 1
    else:
        tests_failed += 1
    
    # Test Piper import
    if test_piper_import():
        tests_passed += 1
    else:
        tests_failed += 1
    
    # Test training environment
    if test_training_environment():
        tests_passed += 1
    else:
        tests_failed += 1
    
    print()
    print("=== Test Results ===")
    print(f"Passed: {tests_passed}")
    print(f"Failed: {tests_failed}")
    
    if tests_failed == 0:
        print("✓ All tests passed! Ready for training.")
    else:
        print("✗ Some tests failed. Please fix issues before training.")
        sys.exit(1)

if __name__ == "__main__":
    main() 