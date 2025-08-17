import asyncio
import edge_tts
import sounddevice as sd
import av
import threading
import io
from typing import Dict

VOICES: Dict[str, str] = {
    "ilir": "sq-AL-IlirNeural",
    "anila": "sq-AL-AnilaNeural",
}

class StreamingPipe(io.RawIOBase):
    def __init__(self):
        super().__init__()
        self.buffer = bytearray()
        self.closed_flag = False
        self.condition = threading.Condition()

    def write(self, data: bytes):
        with self.condition:
            self.buffer.extend(data)
            self.condition.notify_all()
        return len(data)

    def read(self, size=-1):
        with self.condition:
            while not self.buffer and not self.closed_flag:
                self.condition.wait()
            if size == -1 or size > len(self.buffer):
                size = len(self.buffer)
            if size == 0 and self.closed_flag:
                return b''
            data = self.buffer[:size]
            del self.buffer[:size]
            return bytes(data)

    def readable(self):
        return True

    def close(self):
        with self.condition:
            self.closed_flag = True
            self.condition.notify_all()
        super().close()

async def tts_stream_play(text: str, voice: str):
    communicate = edge_tts.Communicate(text, voice)
    pipe = StreamingPipe()

    # Buffer chunks until we get first full OGG header page (starts with 'OggS')
    ogg_buffer = bytearray()
    ogg_header_found = False

    def decode_and_play():
        try:
            container = av.open(pipe, format="ogg")
            audio_stream = next(s for s in container.streams if s.type == "audio")
            sample_rate = audio_stream.codec_context.sample_rate
            channels = audio_stream.codec_context.channels

            with sd.OutputStream(
                samplerate=sample_rate,
                channels=channels,
                dtype="float32"
            ) as stream:
                for packet in container.demux(audio_stream):
                    for frame in packet.decode():
                        pcm = frame.to_ndarray(format='flt')
                        stream.write(pcm)
        except Exception as e:
            print(f"Decoder error: {e}")

    thread = threading.Thread(target=decode_and_play, daemon=True)
    thread.start()

    print(f"Speaking with voice {voice}...")

    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            if not ogg_header_found:
                ogg_buffer.extend(chunk["data"])
                # Look for first OggS signature
                index = ogg_buffer.find(b'OggS')
                if index != -1 and len(ogg_buffer) > index + 27:
                    # The OGG page header is at least 27 bytes + segment table
                    # Segment table size is at ogg_buffer[index+26]
                    segment_count = ogg_buffer[index + 26]
                    header_len = 27 + segment_count
                    if len(ogg_buffer) >= index + header_len:
                        ogg_header_found = True
                        # Send all buffered data from header to pipe
                        pipe.write(ogg_buffer[index:])
                        ogg_buffer.clear()
                # Not enough data yet, keep buffering
            else:
                # After header found, write data directly
                pipe.write(chunk["data"])

        elif chunk["type"] == "WordBoundary":
            print(f"Speaking word: {chunk['text']}")

    pipe.close()
    thread.join()
    print("\nFinished speaking.")

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("text", help="Text to speak")
    parser.add_argument("--voice", choices=VOICES.keys(), default="anila")
    args = parser.parse_args()

    asyncio.run(tts_stream_play(args.text, VOICES[args.voice]))

if __name__ == "__main__":
    main()
