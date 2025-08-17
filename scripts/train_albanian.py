#!/usr/bin/env python3
"""
Training script for Albanian voice using Piper TTS.
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path

def check_prerequisites():
    """Check if all prerequisites are met."""
    print("Checking prerequisites...")
    
    # Check if we're in the right directory
    piper_root = Path("../../")
    if not (piper_root / "src" / "piper").exists():
        print("Error: This script must be run from the albanian_voice_setup directory")
        print("Make sure you're in the piper1-gpl repository")
        return False
    
    # Check if training dependencies are installed
    try:
        import torch
        import lightning
        print(f"✓ PyTorch {torch.__version__}")
        print(f"✓ Lightning {lightning.__version__}")
    except ImportError as e:
        print(f"✗ Missing dependency: {e}")
        return False
    
    # Check if espeak-ng is available
    try:
        result = subprocess.run(["espeak-ng", "--version"], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("✓ espeak-ng available")
        else:
            print("✗ espeak-ng not working properly")
            return False
    except FileNotFoundError:
        print("✗ espeak-ng not found. Please install espeak-ng")
        return False
    
    return True

def build_extensions():
    """Build required Cython extensions."""
    print("Building Cython extensions...")
    
    piper_root = Path("../../")
    
    # Build monotonic align
    build_script = piper_root / "build_monotonic_align.sh"
    if build_script.exists():
        try:
            subprocess.run([str(build_script)], check=True, cwd=piper_root)
            print("✓ Monotonic align built successfully")
        except subprocess.CalledProcessError:
            print("✗ Failed to build monotonic align")
            return False
    else:
        print("✗ build_monotonic_align.sh not found")
        return False
    
    # Build espeakbridge
    try:
        subprocess.run([
            sys.executable, "setup.py", "build_ext", "--inplace"
        ], check=True, cwd=piper_root)
        print("✓ espeakbridge built successfully")
    except subprocess.CalledProcessError:
        print("✗ Failed to build espeakbridge")
        return False
    
    return True

def run_training(args):
    """Run the training process."""
    print("Starting Albanian voice training...")
    
    # Paths
    piper_root = Path("../../")
    csv_path = Path(args.csv_path).resolve()
    audio_dir = Path(args.audio_dir).resolve()
    config_path = Path(args.config_path).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    
    # Check if files exist
    if not csv_path.exists():
        print(f"Error: CSV file {csv_path} does not exist")
        return False
    
    if not audio_dir.exists():
        print(f"Error: Audio directory {audio_dir} does not exist")
        return False
    
    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Training command
    cmd = [
        sys.executable, "-m", "piper.train", "fit",
        "--data.voice_name", "albanian",
        "--data.csv_path", str(csv_path),
        "--data.audio_dir", str(audio_dir),
        "--model.sample_rate", str(args.sample_rate),
        "--data.espeak_voice", "sq",
        "--data.cache_dir", str(cache_dir),
        "--data.config_path", str(config_path),
        "--data.batch_size", str(args.batch_size),
        "--trainer.max_epochs", str(args.max_epochs),
        "--trainer.accelerator", args.accelerator,
        "--trainer.devices", str(args.devices),
        "--trainer.default_root_dir", str(output_dir),
        "--trainer.log_every_n_steps", "10",
        "--trainer.val_check_interval", "0.25",
        "--model.hidden_channels", "192",
        "--model.filter_channels", "768",
        "--model.n_heads", "2",
        "--model.n_layers", "6",
        "--model.kernel_size", "3",
        "--model.p_dropout", "0.1",
        "--model.resblock", "1",
        "--model.resblock_kernel_sizes", "[3,7,11]",
        "--model.upsample_rates", "[8,8,2,2]",
        "--model.upsample_initial_channel", "512",
        "--model.upsample_kernel_sizes", "[16,16,4,4]",
        "--model.n_layers_q", "3",
        "--model.use_spectral_norm", "False",
        "--model.gin_channels", "256"
    ]
    
    # Add checkpoint if provided
    if args.checkpoint:
        cmd.extend(["--ckpt_path", str(args.checkpoint)])
    
    print("Training command:")
    print(" ".join(cmd))
    print()
    
    # Run training
    try:
        subprocess.run(cmd, check=True, cwd=piper_root)
        print("✓ Training completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Training failed with error: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Train Albanian voice model")
    parser.add_argument("--csv-path", default="data/metadata.csv",
                       help="Path to CSV metadata file")
    parser.add_argument("--audio-dir", default="data/processed_audio",
                       help="Directory containing audio files")
    parser.add_argument("--config-path", default="config/sq_AL-albanian-medium.onnx.json",
                       help="Path to voice config file")
    parser.add_argument("--cache-dir", default="output/cache",
                       help="Directory for training cache")
    parser.add_argument("--output-dir", default="output/checkpoints",
                       help="Directory for training outputs")
    parser.add_argument("--sample-rate", type=int, default=22050,
                       help="Audio sample rate")
    parser.add_argument("--batch-size", type=int, default=16,
                       help="Training batch size")
    parser.add_argument("--max-epochs", type=int, default=1000,
                       help="Maximum training epochs")
    parser.add_argument("--accelerator", default="auto",
                       choices=["auto", "cpu", "gpu", "cuda"],
                       help="Training accelerator")
    parser.add_argument("--devices", type=int, default=1,
                       help="Number of devices to use")
    parser.add_argument("--checkpoint", default=None,
                       help="Path to checkpoint for fine-tuning")
    parser.add_argument("--skip-checks", action="store_true",
                       help="Skip prerequisite checks")
    
    args = parser.parse_args()
    
    print("=== Albanian Voice Training Setup ===")
    print()
    
    # Check prerequisites
    if not args.skip_checks:
        if not check_prerequisites():
            print("Prerequisite checks failed!")
            sys.exit(1)
        
        if not build_extensions():
            print("Extension building failed!")
            sys.exit(1)
    
    # Run training
    if run_training(args):
        print("Training completed successfully!")
        print(f"Checkpoints saved to: {args.output_dir}")
        print(f"Config file saved to: {args.config_path}")
    else:
        print("Training failed!")
        sys.exit(1)

if __name__ == "__main__":
    main() 