# YouTube to WAV and Whisper Transcriber

This pipeline automates the process of downloading audio from YouTube videos, converting them to WAV format, and then transcribing the audio using the Whisper model.

## Setup

1.  **Clone the repository (if you haven't already):**
    ```bash
    git clone <repository_url>
    cd PiperTTS_Albanian/Pipeline
    ```



2.  **Install required packages:**
    ```bash
    pip install -r requirements.txt
    pip install openai-whisper
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124


    ```
    

## Usage

To use the script, you need a CSV file containing YouTube URLs in a column named "Url".

Run the script from the command line:

```bash
python run.py -f <path_to_csv_file> -d <download_directory>
```

**Arguments:**

*   `-f` or `--file`: **(Required)** Path to the CSV file containing YouTube URLs.
*   `-d` or `--download_dir`: **(Optional)** Directory to save downloaded WAV files and transcriptions. Defaults to `downloads`.

**Example:**

If you have a CSV file named `urls.csv` in the same directory as `run.py`, and you want to save the output to a folder named `audio_transcriptions`:

```bash
python run.py -f urls.csv -d audio_transcriptions
```

The script will:

1.  Read YouTube URLs from the specified CSV file.
2.  Download the audio for each URL and convert it to a WAV file, named after the YouTube video ID.
3.  Transcribe the generated WAV file using the Whisper model (base model, Albanian language).
4.  Save the transcription to a corresponding `.txt` file in the same directory as the WAV file.