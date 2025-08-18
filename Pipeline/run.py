import argparse
import os
import pandas as pd
import yt_dlp
import whisper

def download_and_convert_to_wav(url, output_path="."):
    try:
        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': os.path.join(output_path, '%(id)s.%(ext)s'), # Use video ID as filename
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'wav',
            }],
            'quiet': True, # Suppress yt-dlp output
            'no_warnings': True,
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info_dict = ydl.extract_info(url, download=True)
            video_id = info_dict.get('id', None)
            if video_id:
                wav_filename = os.path.join(output_path, f"{video_id}.wav")
                print(f"Downloaded and converted {url} to {wav_filename}")
                return wav_filename
            else:
                print(f"Could not get video ID for {url}")
                return None

    except Exception as e:
        print(f"Error downloading or converting {url}: {str(e)}")
        return None

def transcribe_audio(audio_path, model):
    try:
        print(f"Transcribing {audio_path}...")
        result = model.transcribe(audio_path, language="albanian")
        return result['text']
    except Exception as e:
        print(f"Error transcribing {audio_path}: {str(e)}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Download YouTube audio, convert to WAV, and transcribe.")
    parser.add_argument("-f", "--file", required=True, help="Path to the CSV file containing YouTube URLs.")
    parser.add_argument("-d", "--download_dir", default="downloads", help="Directory to save downloaded WAV files and transcriptions.")
    
    args = parser.parse_args()

    # Create download directory if it doesn't exist
    os.makedirs(args.download_dir, exist_ok=True)

    # Load Whisper model
    print("Loading Whisper model...")
    model = whisper.load_model("large ")
    print("Whisper model loaded.")

    # Read CSV file
    try:
        df = pd.read_csv(args.file)
        if 'Url' not in df.columns:
            raise ValueError("CSV file must contain a 'Url' column.")
    except FileNotFoundError:
        print(f"Error: CSV file not found at {args.file}")
        return
    except ValueError as e:
        print(f"Error reading CSV: {e}")
        return

    for index, row in df.iterrows():
        youtube_url = row['Url']
        print(f"Processing URL: {youtube_url}")
        
        wav_file = download_and_convert_to_wav(youtube_url, args.download_dir)
        
        if wav_file:
            transcription = transcribe_audio(wav_file, model)
            if transcription:
                txt_filename = os.path.splitext(wav_file)[0] + ".txt"
                with open(txt_filename, "w", encoding="utf-8") as f:
                    f.write(transcription)
                print(f"Transcription saved to {txt_filename}")
            else:
                print(f"No transcription generated for {wav_file}")
        else:
            print(f"Skipping transcription for {youtube_url} due to download/conversion error.")

if __name__ == "__main__":
    main()
