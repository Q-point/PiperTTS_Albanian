import edge_tts
import asyncio
import sounddevice as sd
import av

async def main():
    voice = "sq-AL-AnilaNeural"
    text = "si jeni njerez, cfare beni, mire se vine, duhet te themi qe kjo ka shume rendesi "

    filename = "output"
    communicate = edge_tts.Communicate(text, voice)

    try:
        # Try to use format arg if supported
        await communicate.save(f"{filename}.ogg", format="audio-ogg-opus")
        fmt = "ogg"
        file = f"{filename}.ogg"
    except TypeError:
        # Fallback: save MP3
        await communicate.save(f"{filename}.mp3")
        fmt = "mp3"
        file = f"{filename}.mp3"

    container = av.open(file, format=fmt)
    audio_stream = next(s for s in container.streams if s.type == "audio")

    with sd.OutputStream(
        samplerate=audio_stream.codec_context.sample_rate,
        channels=audio_stream.codec_context.channels,
        dtype='float32'
    ) as stream:
        for packet in container.demux(audio_stream):
            for frame in packet.decode():
                pcm = frame.to_ndarray(format="flt")
                stream.write(pcm)

if __name__ == "__main__":
    asyncio.run(main())
