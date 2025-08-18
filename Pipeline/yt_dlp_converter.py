import yt_dlp
import os

def download_and_convert_to_wav(url):
    try:
        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': '%(title)s.%(ext)s',
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'wav',
            }],
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
            print(f"Download and conversion to WAV completed!")

    except Exception as e:
        print(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    print("YouTube to WAV Converter")
    print("This tool downloads YouTube videos and converts them to WAV format.\n")
    
    while True:
        youtube_url = input("Enter the YouTube URL (Type 'exit' to quit): ")
        if youtube_url.lower() == 'exit':
            break
        download_and_convert_to_wav(youtube_url)