# PyThaiTTS-Velocity

**High-quality Thai TTS built for speed.**

Open-source Thai text-to-speech library in Python

[Google Colab](https://colab.research.google.com/github/PyThaiNLP/PyThaiTTS/blob/main/notebook/use_fastthaig2p.ipynb) | [Docs](https://pythainlp.github.io/PyThaiTTS/) | [Notebooks](https://github.com/PyThaiNLP/PyThaiTTS/tree/main/notebook)
<a href="https://pepy.tech/project/pythaitts"><img alt="Download" src="https://pepy.tech/badge/pythaitts/month"/></a>

License: [Apache-2.0 License](https://github.com/PyThaiNLP/pythaitts/blob/main/LICENSE)

## Install

Install by pip:

```sh
pip install pythaitts
```

A wheel ships an optional C++ accelerator. It is downloaded and used
automatically when it imports; when it cannot be built (no compiler) the
package falls back to the equivalent pure-Python implementation. To build it
from a source checkout, install the build extra first:

```sh
pip install ".[build]"
```

The accelerator covers audio conversion only; text normalization and
tokenization always run in Python so they behave identically everywhere. It is
on by default — set `PYTHAITTS_NATIVE=0` to force the pure-Python path.

## Usage

### Basic Usage

```python
from pythaitts import TTS

tts = TTS()
file = tts.tts("ภาษาไทย ง่าย มาก มาก", filename="cat.wav") # It will get wav file path.
wave = tts.tts("ภาษาไทย ง่าย มาก มาก",return_type="waveform") # It will get waveform.
```

All backends share one output contract: `return_type="waveform"` always returns a
1-D `numpy.float32` mono array in [-1, 1], and files are written at the backend's
own sample rate. Ask the loaded model instead of hard-coding values:

```python
print(tts.sample_rate)  # e.g. 24000 for fastthaig2p
print(tts.voices())     # e.g. ["thai_som"] ([] means a single fixed voice)
```

Long text is handled for you: input exceeding the Kokoro phoneme limit
(510 phonemes) is chunked automatically and joined with crossfades.
`speed` is a per-call parameter (`tts.tts(text, speed=1.2)`) and never changes
the model's configured default.

### Configuration with TTSConfig

```python
from pythaitts import TTS, TTSConfig

tts = TTS(config=TTSConfig(pretrained="fastthaig2p", device="cpu"))
# Explicit arguments win over the config:
tts = TTS(device="cuda", config=TTSConfig(device="cpu"))
```

### SSML-lite: breaks and prosody

```python
ssml = (
    '<speak>สวัสดีครับ<break time="600ms"/>'
    '<prosody rate="1.4" volume="+3dB">ช่วงนี้พูดเร็วขึ้น</prosody>'
    " จบครับ</speak>"
)
wave = tts.tts(ssml, return_type="waveform")  # break = real silence, rate/volume applied per segment
```

Supported: `<break time="500ms"|"2s" strength="weak|medium|strong"/>` and
`<prosody rate="1.5"|"150%"|"slow"|"fast" volume="+3dB"|"-2dB"|"50%">`.
Other tags (`<speak>`, `<emphasis>`, `<p>`, ...) are transparent.
Pass `ssml=False` to flatten markup to plain text (breaks become comma pauses).
`pitch` is parsed but not supported by the Kokoro backends.

### Async API

```python
import asyncio

wave = asyncio.run(tts.atts("สวัสดีครับ", return_type="waveform"))

async def main():
    async for chunk in tts.astream("สวัสดีครับ ยินดีต้อนรับ"):
        pass  # play or forward each float32 chunk
```

### Using Different TTS Models

PyThaiTTS supports multiple TTS models. You can specify which model to use:

```python
from pythaitts import TTS

# Use FastThaiG2P (default) (default voice: thai_som)
tts = TTS(pretrained="fastthaig2p")
file = tts.tts("สวัสดีครับ", speaker_idx="thai_som", filename="output.wav")

# Use MakHamTTS Paradee (standalone, single-voice 8MB quantized INT8 ONNX model, offline without download)
tts = TTS(pretrained="makham_paradee")
file = tts.tts("สวัสดีค่ะ", filename="output.wav")

# Use MakHamTTS (Kokoro-82M Thai base model, voices: newvoice_female, newvoice_male)
tts = TTS(pretrained="makham")
file = tts.tts("สวัสดีค่ะ", speaker_idx="newvoice_female", filename="output.wav")

# Use Lunarlist ONNX
tts = TTS(pretrained="lunarlist_onnx")
file = tts.tts("ภาษาไทย ง่าย มาก", filename="output.wav")

# Use VachanaTTS (default voices: th_f_1, th_m_1, th_f_2, th_m_2)
tts = TTS(pretrained="vachana")
file = tts.tts("สวัสดีครับ", speaker_idx="th_f_1", filename="output.wav")

# Use KhanomTan
tts = TTS(pretrained="khanomtan")
file = tts.tts("ภาษาไทย", speaker_idx="Linda", filename="output.wav")
```

### Loudness and delivery-rate conversion

Waveforms can be measured, loudness-normalized (RMS gain + soft limiter instead
of hard clipping), and written at a delivery sample rate such as 16 kHz:

```python
from pythaitts.audio import measure_audio, normalize_loudness, write_wav

wave = tts.tts("สวัสดีครับ", return_type="waveform")
print(measure_audio(wave))  # peak/RMS in linear and dBFS
wave = normalize_loudness(wave, target_rms_dbfs=-16.0)
write_wav("hello_16k.wav", wave, tts.sample_rate, target_sample_rate=16000)
```

### Real-time / Streaming TTS (FastThaiG2P)
PyThaiTTS supports low-latency, real-time streaming speech synthesis with FastThaiG2P, making it ideal for conversational voice agents and LLM streaming:

#### 1. Streaming Audio from Text

Synthesize chunk-by-chunk in real time:

```python
from pythaitts import TTS

tts = TTS(pretrained="fastthaig2p")

# Stream audio chunks as float32 NumPy arrays at tts.sample_rate
# (the next chunk is synthesized ahead while you consume the current one)
for audio_chunk in tts.stream("สวัสดีครับ ยินดีต้อนรับสู่ระบบเรียลไทม์ทีทีเอส"):
    print(f"Audio chunk shape: {audio_chunk.shape}")

# Stream raw 16-bit PCM bytes (for WebSockets or PyAudio)
for pcm_bytes in tts.stream("สวัสดีครับ", return_type="bytes"):
    # send over websocket or write to audio stream
    pass
```

#### 2. Streaming from an LLM Token Stream

Feed tokens directly from an LLM or generator into `tts.stream()`:

```python
from pythaitts import TTS

tts = TTS()

def token_stream():
    tokens = ["สวัสดี", "ครับ", " ", "นี่", "คือ", "การ", "สตรีม", "มิ่ง"]
    for tok in tokens:
        yield tok

for audio_chunk in tts.stream(token_stream()):
    # Process or play chunk with low latency
    pass
```

#### 3. Integration with the RealtimeTTS Library

You can use FastThaiG2P as an engine with [KoljaB/RealtimeTTS](https://github.com/KoljaB/RealtimeTTS):

```sh
pip install pythaitts[realtime]
```

```python
from RealtimeTTS import TextToAudioStream
from pythaitts.realtime import FastThaiG2PEngine

engine = FastThaiG2PEngine()
stream = TextToAudioStream(engine)
stream.feed("สวัสดีครับ วันนี้อากาศดีมาก")
stream.play()
```


### Thai-English Code-Switching (FastThaiG2P)

`FastThaiG2P` automatically supports Thai-English code-switching text by converting English words into English IPA and adapting them into Thai IPA phonemes (Thai-style English pronunciation), while spelling out English acronyms and single letters in Thai (e.g., `SMS` -> `เอสเอ็มเอส`, `แผน A` -> `แผน เอ`):

```python
from pythaitts import TTS

tts = TTS(pretrained="fastthaig2p")
file = tts.tts("วันนี้เรามี meeting เรื่อง project ใหม่", filename="code_switch.wav")
```

You can also use the English-to-Thai-IPA G2P utilities directly:

```python
from pythaitts import EnglishG2P, en_g2p, en_to_ipa, en_ipa_to_thai_ipa

# Convert English word -> English IPA -> Thai IPA
print(en_to_ipa("computer"))                    # Output: /kəmˈpjuː.tɚ/
print(en_ipa_to_thai_ipa("/kəmˈpjuː.tɚ/"))      # Output: /kʰɔm˧.pʰiw˧.tɤː˥˩/
print(en_g2p("computer"))                       # Output: /kʰɔm˧.pʰiw˧.tɤː˥˩/

# Or use the EnglishG2P class
eng = EnglishG2P()
print(eng("project"))                           # Output: /proː˧.t͡ɕek̚˨˩/
```


### Custom Word Pronunciation Dictionary

PyThaiTTS supports custom word dictionaries to define custom Thai pronunciation (as Thai text reading or IPA phonemes) for specific words, acronyms, or names.

Dictionaries can be passed as Python dicts, JSON files, or delimited text files (TSV, CSV, or colon-separated):

```python
from pythaitts import TTS

# 1. Provide custom Thai pronunciation (hyphenated or plain text)
custom_dict = {
    "เพชรบุรี": "เพ็ด-ชะ-บุ-รี",
    "สถิติ": "สะ-ถิ-ติ",
    "ChatGPT": "แชตจีพีที",
}

tts = TTS(custom_dict=custom_dict)
tts.tts("ยินดีต้อนรับสู่เพชรบุรี", filename="custom.wav")

# 2. Or pass per-call or with IPA phonemes directly
tts.tts(
    "ผมไปเพชรบุรี",
    custom_dict={"เพชรบุรี": "/pʰet̚˨˩.t͡ɕʰa˦˥.bu˨˩.riː˧/"},
    filename="ipa.wav",
)

# 3. Add or update custom words dynamically
tts.add_custom_dict({"ก.พ.": "กอ-พอ"})

# 4. Load from a JSON or TSV file
tts.set_custom_dict("my_words.json")

# Persistent user lexicon: pronunciations saved to a JSON file survive restarts
tts.add_custom_word("เพชรบุรี", "เพ็ดชะบุรี", lexicon_path="my_lexicon.json")
tts.save_custom_dict("my_lexicon.json")
```

You can also use custom dictionaries with G2P directly:

```python
from pythaitts.pretrained.fastthaig2p import G2P

g2p = G2P(custom_dict={"เพชรบุรี": "เพ็ด-ชะ-บุ-รี"})
print(g2p.convert("ผมไปเพชรบุรี"))
```


### Text Preprocessing

PyThaiTTS includes automatic text preprocessing to improve TTS quality:
- **Number to Thai text conversion**: Converts digits (e.g., "123") to Thai text (e.g., "หนึ่งร้อยยี่สิบสาม")
- **Extended number formats**: IP addresses (`192.168.1.1`), ranges (`1-5` → หนึ่งถึงห้า), slash dates (`1/1/2567`), percents (`50%`), and currency symbols (`฿100`, `$9.99`)
- **Mai yamok (ๆ) expansion**: Expands the Thai repetition character (e.g., "ดีๆ" becomes "ดีดี")
- **LLM/Markdown cleanup** (`clean_llm=True`, default in `tts()`): strips Markdown/HTML decoration, bare URLs, and emoji so LLM output is not read aloud verbatim; link text and code-fence contents are kept. Disable with `clean_llm=False`.

Preprocessing is enabled by default:

```python
from pythaitts import TTS

tts = TTS()
# Automatic preprocessing: "มี 5 คนๆ" becomes "มี ห้า คนคน"
file = tts.tts("มี 5 คนๆ", filename="output.wav")
```

You can disable preprocessing if needed:

```python
file = tts.tts("มี 5 คนๆ", preprocess=False, filename="output.wav")
```

You can also use preprocessing functions directly:

```python
from pythaitts import num_to_thai, expand_maiyamok, preprocess_text

# Convert numbers to Thai text
print(num_to_thai("123"))  # Output: หนึ่งร้อยยี่สิบสาม

# Expand mai yamok
print(expand_maiyamok("ดีๆ"))  # Output: ดีดี

# Full preprocessing
print(preprocess_text("มี 5 คนๆ"))  # Output: มี ห้า คนคน
```

You can see more at [https://pythainlp.github.io/PyThaiTTS/](https://pythainlp.github.io/PyThaiTTS/).
