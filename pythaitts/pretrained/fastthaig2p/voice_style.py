import numpy as np


VOICE_STYLE_PRESETS = {
    "natural": (0.0, 0.0),
    "low": (-0.75, 0.0),
    "high": (0.75, 0.0),
    "warm": (-0.35, -0.6),
    "bright": (0.35, 0.6),
    "soft": (-0.25, -0.4),
}

_ALIASES = {
    "ธรรมชาติ": "natural",
    "ปกติ": "natural",
    "ต่ำ": "low",
    "สูง": "high",
    "แหลม": "high",
    "อุ่น": "warm",
    "ใส": "bright",
    "นุ่ม": "soft",
}


def normalize_voice_style(style):
    if not isinstance(style, str):
        raise TypeError("voice_style must be a string.")
    normalized = style.strip().lower()
    normalized = _ALIASES.get(normalized, normalized)
    if normalized not in VOICE_STYLE_PRESETS:
        choices = ", ".join(VOICE_STYLE_PRESETS)
        raise ValueError(f"Unsupported voice_style '{style}'. Choose from: {choices}.")
    return normalized


def _apply_spectral_tilt(audio, sample_rate, tilt_db):
    if tilt_db == 0.0 or audio.size < 2:
        return audio
    padding = min(audio.size, max(1, sample_rate // 20))
    padded = np.pad(audio, (padding, padding), mode="reflect")
    spectrum = np.fft.rfft(padded)
    frequencies = np.fft.rfftfreq(padded.size, d=1.0 / sample_rate)
    nyquist = sample_rate / 2.0
    low_edge = min(2000.0, nyquist)
    high_edge = min(5000.0, nyquist)
    if high_edge <= low_edge:
        high_edge = nyquist
    gains_db = np.interp(
        frequencies,
        [0.0, low_edge, high_edge, nyquist],
        [0.0, 0.0, tilt_db, tilt_db],
    )
    shaped = np.fft.irfft(spectrum * np.power(10.0, gains_db / 20.0), n=padded.size)
    result = shaped[padding:-padding].astype(np.float32, copy=False)
    peak = float(np.max(np.abs(result)))
    if peak > 1.0:
        result = result / peak
    return result


def apply_voice_style(audio, style="natural", sample_rate=24000):
    style = normalize_voice_style(style)
    pitch_steps, tilt_db = VOICE_STYLE_PRESETS[style]
    if style == "natural" or audio.size == 0:
        return audio

    try:
        import librosa
    except ImportError as exc:
        raise ImportError(
            "Voice style presets require librosa. Install it with "
            '`pip install "PyThaiTTS-Velocity[voice-style]"`.'
        ) from exc

    n_fft = 512 if style == "high" else 2048
    shifted = librosa.effects.pitch_shift(
        y=np.asarray(audio, dtype=np.float32),
        sr=sample_rate,
        n_steps=pitch_steps,
        n_fft=n_fft,
        hop_length=n_fft // 4,
    )
    styled = np.asarray(shifted, dtype=np.float32)
    if styled.shape != audio.shape:
        raise RuntimeError(
            f"Pitch shifter changed the audio shape from {audio.shape} to {styled.shape}."
        )
    return _apply_spectral_tilt(styled, sample_rate, tilt_db)
