#!/usr/bin/env python3
"""
Comprehensive setup script for Albanian voice training.
This script automates the entire process from audio preprocessing to training.
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
import time

def run_script(script_path, description, *args):
    """Run a Python script with arguments."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"{'='*60}")
    
    cmd = [sys.executable, str(script_path)] + list(args)
    print(f"Command: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True, cwd=Path.cwd())
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed with error: {e}")
        return False

def check_dependencies():
    """Check if all required dependencies are installed."""
    print("Checking dependencies...")
    
    required_packages = [
        "torch", "torchaudio", "lightning", "librosa", 
        "soundfile", "numpy", "pandas", "tqdm"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} - missing")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        print("Please install them with:")
        print(f"pip install {' '.join(missing_packages)}")
        return False
    
    print("✓ All dependencies are installed")
    return True

def setup_directories():
    """Create necessary directories."""
    print("Setting up directories...")
    
    directories = [
        "data/raw_audio",
        "data/processed_audio", 
        "data/transcriptions",
        "output/models",
        "output/checkpoints",
        "output/cache"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created {directory}")
    
    return True

def main():
    parser = argparse.ArgumentParser(description="Complete Albanian voice setup")
    parser.add_argument("--skip-deps", action="store_true",
                       help="Skip dependency checks")
    parser.add_argument("--skip-audio", action="store_true",
                       help="Skip audio preprocessing")
    parser.add_argument("--skip-transcribe", action="store_true",
                       help="Skip transcription")
    parser.add_argument("--skip-csv", action="store_true",
                       help="Skip CSV generation")
    parser.add_argument("--skip-test", action="store_true",
                       help="Skip testing")
    parser.add_argument("--skip-train", action="store_true",
                       help="Skip training")
    parser.add_argument("--whisper-model", default="base",
                       choices=["tiny", "base", "small", "medium", "large"],
                       help="Whisper model to use for transcription")
    parser.add_argument("--batch-size", type=int, default=16,
                       help="Training batch size")
    parser.add_argument("--max-epochs", type=int, default=1000,
                       help="Maximum training epochs")
    parser.add_argument("--checkpoint", default=None,
                       help="Path to checkpoint for fine-tuning")
    
    args = parser.parse_args()
    
    print("=== Albanian Voice Complete Setup ===")
    print("This script will set up everything needed for Albanian voice training.")
    print()
    
    # Check if we're in the right directory
    if not Path("scripts").exists():
        print("Error: This script must be run from the albanian_voice_setup directory")
        sys.exit(1)
    
    # Check dependencies
    if not args.skip_deps:
        if not check_dependencies():
            print("Dependency check failed. Please install missing packages.")
            sys.exit(1)
    
    # Setup directories
    setup_directories()
    
    # Step 1: Audio preprocessing
    if not args.skip_audio:
        if not run_script("scripts/audio_preprocessing.py", "Audio preprocessing"):
            print("Audio preprocessing failed!")
            sys.exit(1)
    
    # Step 2: Transcription
    if not args.skip_transcribe:
        if not run_script("scripts/transcribe_audio.py", "Audio transcription", 
                         "--model", args.whisper_model):
            print("Transcription failed!")
            sys.exit(1)
    
    # Step 3: CSV generation
    if not args.skip_csv:
        if not run_script("scripts/create_csv.py", "CSV generation", "--validate"):
            print("CSV generation failed!")
            sys.exit(1)
    
    # Step 4: Testing
    if not args.skip_test:
        if not run_script("scripts/test_albanian.py", "Testing setup"):
            print("Testing failed!")
            sys.exit(1)
    
    # Step 5: Training
    if not args.skip_train:
        train_args = [
            "--batch-size", str(args.batch_size),
            "--max-epochs", str(args.max_epochs)
        ]
        
        if args.checkpoint:
            train_args.extend(["--checkpoint", args.checkpoint])
        
        if not run_script("scripts/train_albanian.py", "Training Albanian voice", *train_args):
            print("Training failed!")
            sys.exit(1)
    
    print("\n" + "="*60)
    print("✓ Albanian voice setup completed successfully!")
    print("="*60)
    
    print("\nNext steps:")
    print("1. Check the output/checkpoints directory for trained models")
    print("2. Export the model to ONNX format using:")
    print("   python -m piper.train.export_onnx --checkpoint output/checkpoints/last.ckpt --output-file output/models/sq_AL-albanian-medium.onnx")
    print("3. Copy the config file to the model directory")
    print("4. Test the voice with Piper")

if __name__ == "__main__":
    main() 