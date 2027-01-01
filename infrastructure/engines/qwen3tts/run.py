"""Qwen3-TTS engine runner for AIStudio Sound.

Runs inside a one-shot container on Conductor's `engine` lane with `/models` mounted read-only
(Weightroom's view) and `/job/in` + `/job/out` for inputs and outputs.

Tools:
  generate     — Synthesize 1..N takes in `custom`, `design`, `clone`, or `design-clone` mode
                 using Weightroom-installed Qwen3-TTS folder checkpoints (official or fine-tunes).
  dialogue     — Synthesize a multi-speaker, multi-line script in one GPU pass, grouping model loads
                 by checkpoint and caching `create_voice_clone_prompt` per cloned voice, writing both
                 individual line WAVs and an assembled, broadcast-leveled `scene.wav` with cue timings.
  analyze      — Probe, normalize to 24 kHz mono PCM16 WAV (when converting uploads), and extract
                 deterministic acoustic measurements + 128-bin waveform peaks.
  postprocess  — Non-destructive trim, loudness normalize, tempo, fades, stitch, mix, and export.
  tokenize     — Qwen3-TTS-Tokenizer-12Hz encode/decode diagnostic round-trip inspection.
"""
import gc
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from engine_job import IN, MODELS, OUT, log, main, result, say

DEFAULT_SAMPLE_RATE = 24000
PEAK_BINS = 128
VALID_LANGUAGES = (
    'Auto', 'English', 'Chinese', 'Japanese', 'Korean',
    'German', 'French', 'Russian', 'Portuguese', 'Spanish', 'Italian',
)
VALID_SPEAKERS = (
    'Vivian', 'Serena', 'Uncle_Fu', 'Dylan', 'Eric',
    'Ryan', 'Aiden', 'Ono_Anna', 'Sohee',
)
DEFAULT_MODEL_PATHS = {
    ('1.7b', 'custom'): 'tts/qwen3-tts/Qwen3-TTS-12Hz-1.7B-CustomVoice',
    ('1.7b', 'design'): 'tts/qwen3-tts/Qwen3-TTS-12Hz-1.7B-VoiceDesign',
    ('1.7b', 'clone'): 'tts/qwen3-tts/Qwen3-TTS-12Hz-1.7B-Base',
    ('0.6b', 'custom'): 'tts/qwen3-tts/Qwen3-TTS-12Hz-0.6B-CustomVoice',
    ('0.6b', 'clone'): 'tts/qwen3-tts/Qwen3-TTS-12Hz-0.6B-Base',
}
DEFAULT_TOKENIZER_PATH = 'audio_encoders/Qwen3-TTS-Tokenizer-12Hz'


# ---- Pure audio & DSP helpers (offline-testable without GPU) -----------------------------------

def resolve_model_dir(model_path, variant, mode, models_root=MODELS):
    """Resolve a Weightroom view-relative model folder (safe against traversal) under `/models`."""
    rel = (model_path or '').strip()
    if not rel:
        rel = DEFAULT_MODEL_PATHS.get((variant, mode), '')
    if not rel:
        raise ValueError(f"No default Qwen3-TTS model exists for variant '{variant}' and mode '{mode}'.")
    rel = rel.lstrip('/')
    if '..' in Path(rel).parts:
        raise ValueError(f"Invalid model path '{rel}'.")
    candidate = Path(models_root) / rel
    if candidate.is_dir():
        return str(candidate)
    # Fallback: if caller passed bare name under tts/qwen3-tts/
    alt = Path(models_root) / 'tts' / 'qwen3-tts' / rel
    if alt.is_dir():
        return str(alt)
    raise FileNotFoundError(
        f"Model folder '/models/{rel}' is not in Weightroom's view. Fetch it in Weightroom or let Sound prepare it first."
    )


def compute_peaks(samples, bins=PEAK_BINS):
    """Compute `bins` normalized peak magnitudes in [0, 1] for instant UI waveform rendering."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    n = len(arr)
    if n == 0:
        return [0.0] * bins
    abs_arr = np.abs(arr)
    edges = np.linspace(0, n, bins + 1, dtype=np.int64)
    peaks = []
    for i in range(bins):
        lo, hi = int(edges[i]), int(edges[i + 1])
        val = float(abs_arr[lo:max(lo + 1, hi)].max()) if lo < n else 0.0
        peaks.append(round(min(1.0, max(0.0, val)), 4))
    return peaks


def measure_audio(samples, sample_rate):
    """Deterministic acoustic measurements on mono float32 samples in [-1, 1]."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        channels = arr.shape[1]
        mono = arr.mean(axis=1)
    else:
        channels = 1
        mono = arr
    n = len(mono)
    seconds = n / float(sample_rate) if sample_rate > 0 else 0.0
    if n == 0:
        return {
            'seconds': 0.0, 'sampleRate': int(sample_rate), 'channels': int(channels),
            'peakDbfs': -96.0, 'rmsDbfs': -96.0, 'lufs': -96.0,
            'leadingSilenceMs': 0, 'trailingSilenceMs': 0, 'clippedSamples': 0,
            'peaks': [0.0] * PEAK_BINS,
        }
    abs_arr = np.abs(mono)
    peak = float(abs_arr.max())
    rms = float(np.sqrt(np.mean(mono * mono)))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-5))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-5))
    # Silence detection at -45 dBFS threshold
    thresh = 10.0 ** (-45.0 / 20.0)
    active = np.nonzero(abs_arr > thresh)[0]
    if len(active) == 0:
        lead_ms = int(round(seconds * 1000))
        trail_ms = 0
    else:
        lead_ms = int(round((int(active[0]) / float(sample_rate)) * 1000))
        trail_ms = int(round(((n - 1 - int(active[-1])) / float(sample_rate)) * 1000))
    clipped = int(np.sum(abs_arr >= 0.995))
    return {
        'seconds': round(seconds, 3),
        'sampleRate': int(sample_rate),
        'channels': int(channels),
        'peakDbfs': round(peak_dbfs, 2),
        'rmsDbfs': round(rms_dbfs, 2),
        # Approximate integrated loudness when ebur128 is unavailable; replaced by real ffmpeg ebur128 when measured
        'lufs': round(rms_dbfs - 0.7, 2),
        'leadingSilenceMs': lead_ms,
        'trailingSilenceMs': trail_ms,
        'clippedSamples': clipped,
        'peaks': compute_peaks(mono),
    }


def measure_ebur128_lufs(wav_path):
    """Measure true EBU R128 integrated loudness (LUFS) via ffmpeg, falling back to None."""
    try:
        proc = subprocess.run(
            ['ffmpeg', '-hide_banner', '-nostats', '-i', str(wav_path), '-af', 'ebur128=framelog=quiet', '-f', 'null', '-'],
            capture_output=True, text=True, timeout=30,
        )
        for line in reversed(proc.stderr.splitlines()):
            if 'I:' in line and 'LUFS' in line:
                parts = line.split('I:')[1].strip().split()
                val = float(parts[0])
                if math.isfinite(val):
                    return round(val, 2)
    except Exception:
        pass
    return None


def trim_audio_silence(samples, sample_rate, threshold_db=-45.0, pad_ms=45):
    """Trim leading and trailing dead air while keeping a gentle natural breath pad."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        mono = arr.mean(axis=1)
    else:
        mono = arr
    if len(mono) == 0:
        return arr
    thresh = 10.0 ** (threshold_db / 20.0)
    active = np.nonzero(np.abs(mono) > thresh)[0]
    if len(active) == 0:
        return arr
    pad = int(round((pad_ms / 1000.0) * sample_rate))
    start = max(0, int(active[0]) - pad)
    end = min(len(arr), int(active[-1]) + 1 + pad)
    out = arr[start:end].copy()
    ramp = min(int(round(0.012 * sample_rate)), len(out) // 4)
    if ramp > 1:
        fade = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
        if out.ndim > 1:
            fade = fade[:, None]
        out[:ramp] *= fade
        out[-ramp:] *= fade[::-1]
    return out


def apply_fades(samples, sample_rate, fade_in_ms=0, fade_out_ms=0):
    arr = np.asarray(samples, dtype=np.float32).copy()
    n = len(arr)
    if n == 0:
        return arr
    if fade_in_ms and fade_in_ms > 0:
        k = min(n, int(round((fade_in_ms / 1000.0) * sample_rate)))
        if k > 1:
            ramp = np.linspace(0.0, 1.0, k, dtype=np.float32)
            arr[:k] *= ramp[:, None] if arr.ndim > 1 else ramp
    if fade_out_ms and fade_out_ms > 0:
        k = min(n, int(round((fade_out_ms / 1000.0) * sample_rate)))
        if k > 1:
            ramp = np.linspace(1.0, 0.0, k, dtype=np.float32)
            arr[-k:] *= ramp[:, None] if arr.ndim > 1 else ramp
    return arr


def apply_ffmpeg_chain(in_wav, out_wav, post):
    """Apply tempo (`atempo`), EBU R128 loudness normalization, or peak normalization via ffmpeg."""
    filters = []
    speed = float(post.get('speed') or 1.0)
    if abs(speed - 1.0) > 1e-3:
        rem = max(0.25, min(4.0, speed))
        while rem > 2.0:
            filters.append('atempo=2.0')
            rem /= 2.0
        while rem < 0.5:
            filters.append('atempo=0.5')
            rem /= 0.5
        filters.append(f'atempo={rem:.4f}')

    norm = str(post.get('normalize') or 'lufs-16').lower()
    if norm == 'lufs-16':
        filters.append('loudnorm=I=-16:TP=-1.5:LRA=11')
    elif norm == 'lufs-14':
        filters.append('loudnorm=I=-14:TP=-1.0:LRA=11')

    if not filters:
        if norm == 'peak':
            data, sr = sf.read(in_wav, dtype='float32')
            peak = float(np.abs(data).max()) if len(data) else 0.0
            if peak > 0:
                target = 10.0 ** (-1.0 / 20.0)  # -1 dBFS
                data = np.clip(data * (target / peak), -1.0, 1.0)
            sf.write(out_wav, data, sr, subtype='PCM_16')
            return
        if str(in_wav) != str(out_wav):
            data, sr = sf.read(in_wav, dtype='float32')
            sf.write(out_wav, data, sr, subtype='PCM_16')
        return

    cmd = ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-i', str(in_wav), '-af', ','.join(filters), '-ar', str(DEFAULT_SAMPLE_RATE), '-ac', '1', '-c:a', 'pcm_s16le', str(out_wav)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg post-processing failed: {proc.stderr.strip()}")


def export_audio_copy(wav_path, out_dir, stem, fmt):
    """Export an additional compressed/lossless copy alongside the canonical WAV."""
    fmt = (fmt or '').strip().lower()
    if not fmt or fmt == 'wav':
        return None
    target = Path(out_dir) / f'{stem}.{fmt}'
    if fmt == 'mp3':
        args = ['-c:a', 'libmp3lame', '-b:a', '192k']
    elif fmt == 'flac':
        args = ['-c:a', 'flac']
    elif fmt == 'ogg':
        args = ['-c:a', 'libvorbis', '-q:a', '6']
    elif fmt == 'm4a':
        args = ['-c:a', 'aac', '-b:a', '192k']
    else:
        raise ValueError(f"Unsupported export format '{fmt}'. Use wav, mp3, flac, ogg, or m4a.")
    proc = subprocess.run(['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-i', str(wav_path), *args, str(target)], capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"Audio export ({fmt}) failed: {proc.stderr.strip()}")
    return target.name


def finalize_clip(samples, sample_rate, out_dir, stem, post=None):
    """Trim, fade, normalize/tempo, write canonical PCM16 WAV + optional export, and measure acoustics."""
    post = post or {}
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if post.get('trimSilence'):
        arr = trim_audio_silence(arr, sample_rate)
    arr = apply_fades(arr, sample_rate, post.get('fadeInMs', 0), post.get('fadeOutMs', 0))
    raw_wav = Path(out_dir) / f'.{stem}.raw.wav'
    final_wav = Path(out_dir) / f'{stem}.wav'
    sf.write(raw_wav, np.clip(arr, -1.0, 1.0), int(sample_rate), subtype='PCM_16')
    apply_ffmpeg_chain(raw_wav, final_wav, post)
    try:
        raw_wav.unlink(missing_ok=True)
    except Exception:
        pass
    final_samples, final_sr = sf.read(final_wav, dtype='float32')
    metrics = measure_audio(final_samples, final_sr)
    measured_lufs = measure_ebur128_lufs(final_wav)
    if measured_lufs is not None:
        metrics['lufs'] = measured_lufs
    exported = export_audio_copy(final_wav, out_dir, stem, post.get('exportFormat'))
    return final_wav.name, exported, metrics


def build_generation_kwargs(sampling):
    """Extract only explicitly provided Qwen3-TTS `model.generate` kwargs."""
    sampling = sampling or {}
    mapping = {
        'doSample': 'do_sample',
        'temperature': 'temperature',
        'topK': 'top_k',
        'topP': 'top_p',
        'repetitionPenalty': 'repetition_penalty',
        'subtalkerDoSample': 'subtalker_dosample',
        'subtalkerTopK': 'subtalker_top_k',
        'subtalkerTopP': 'subtalker_top_p',
        'subtalkerTemperature': 'subtalker_temperature',
        'maxNewTokens': 'max_new_tokens',
    }
    out = {}
    for src, dst in mapping.items():
        val = sampling.get(src)
        if val is not None:
            out[dst] = val
    return out


def validate_generate_args(a):
    """Deterministic validation before loading any weights."""
    mode = str(a.get('mode') or 'design').strip().lower()
    if mode not in ('custom', 'design', 'clone', 'design-clone'):
        raise ValueError("mode must be 'custom', 'design', 'clone', or 'design-clone'.")
    variant = str(a.get('variant') or '1.7b').strip().lower()
    if variant not in ('1.7b', '0.6b'):
        raise ValueError("variant must be '1.7b' or '0.6b'.")
    if variant == '0.6b' and mode in ('design', 'design-clone'):
        raise ValueError("VoiceDesign is only available on the 1.7B model. Switch variant to '1.7b'.")
    if variant == '0.6b' and mode == 'custom' and str(a.get('instruct') or '').strip():
        raise ValueError("Natural-language instruction control on CustomVoice requires the 1.7B model. Switch to '1.7b' or leave instruct empty.")
    text = str(a.get('text') or '').strip()
    texts = [str(t).strip() for t in (a.get('texts') or []) if str(t).strip()]
    if not text and not texts:
        raise ValueError("Give the words to speak in 'text'.")
    if mode == 'custom':
        speaker = str(a.get('speaker') or '').strip()
        if not speaker:
            raise ValueError(f"CustomVoice needs a 'speaker' ({', '.join(VALID_SPEAKERS)}).")
    if mode in ('design', 'design-clone'):
        if not str(a.get('instruct') or '').strip():
            raise ValueError("VoiceDesign needs an 'instruct' voice description.")
    if mode == 'clone':
        if not str(a.get('refAudio') or '').strip():
            raise ValueError("Voice clone needs a 'refAudio' input file.")
        if not a.get('xVectorOnly') and not str(a.get('refText') or '').strip():
            raise ValueError("Full ICL voice cloning requires 'refText' (the exact transcript of the reference audio), or enable 'xVectorOnly'.")
    return mode, variant


# ---- GPU / Qwen3-TTS Runtime -------------------------------------------------------------------

def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_tts_model(model_dir, device='cuda:0'):
    import torch
    from qwen_tts import Qwen3TTSModel
    use_cuda = device.startswith('cuda') and torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32
    dev = device if use_cuda else 'cpu'
    # Try flash_attention_2 if installed, else sdpa, else eager
    attn = 'sdpa' if use_cuda else 'eager'
    if use_cuda:
        try:
            import flash_attn  # noqa: F401
            attn = 'flash_attention_2'
        except Exception:
            attn = 'sdpa'
    try:
        return Qwen3TTSModel.from_pretrained(model_dir, device_map=dev, dtype=dtype, attn_implementation=attn)
    except Exception:
        return Qwen3TTSModel.from_pretrained(model_dir, device_map=dev, dtype=dtype, attn_implementation='eager')


def unload_model(model):
    import torch
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def vram_peak_gb():
    import torch
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)


def ensure_mono_24k_wav(src_path, scratch_wav):
    """Convert any input audio (mp3, flac, ogg, m4a, stereo wav) into clean mono 24 kHz PCM16 WAV."""
    cmd = ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-i', str(src_path), '-ar', str(DEFAULT_SAMPLE_RATE), '-ac', '1', '-c:a', 'pcm_s16le', str(scratch_wav)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"Could not decode input audio '{Path(src_path).name}': {proc.stderr.strip()}")
    return str(scratch_wav)


def tool_generate(a):
    mode, variant = validate_generate_args(a)
    language = str(a.get('language') or 'Auto').strip() or 'Auto'
    sampling = a.get('sampling') or {}
    post = a.get('postprocess') or {}
    gen_kwargs = build_generation_kwargs(sampling)
    non_streaming = bool(sampling.get('nonStreamingMode', True))
    seeds = a.get('seeds')
    if not isinstance(seeds, list) or not seeds:
        base_seed = int(a.get('seed') if a.get('seed') is not None else random.randint(1, 2_147_483_647))
        count = max(1, min(8, int(a.get('count') or 1)))
        seeds = [base_seed + i for i in range(count)]
    else:
        seeds = [int(s) for s in seeds[:8]]

    texts = [str(t).strip() for t in (a.get('texts') or []) if str(t).strip()]
    if not texts:
        texts = [str(a.get('text')).strip()]

    t0 = time.time()
    takes_out = []
    voice_ref_info = None

    if mode == 'design-clone':
        design_dir = resolve_model_dir(a.get('designModelPath') or a.get('modelPath'), '1.7b', 'design')
        clone_dir = resolve_model_dir(a.get('cloneModelPath'), '1.7b', 'clone')
        ref_text = str(a.get('refText') or texts[0]).strip()
        ref_lang = str(a.get('refLanguage') or language).strip() or 'Auto'
        instruct = str(a.get('instruct')).strip()
        design_seed = int(a.get('designSeed') if a.get('designSeed') is not None else seeds[0])

        say('Loading Qwen3-TTS 1.7B VoiceDesign', 5, 100)
        design_model = load_tts_model(design_dir)
        say('Designing voice reference', 20, 100)
        set_seed(design_seed)
        ref_wavs, ref_sr = design_model.generate_voice_design(
            text=ref_text, language=ref_lang, instruct=instruct,
            non_streaming_mode=non_streaming, **gen_kwargs,
        )
        ref_file, _, ref_metrics = finalize_clip(ref_wavs[0], ref_sr, OUT, 'voice_reference', {'trimSilence': True, 'normalize': 'peak'})
        voice_ref_info = {'file': ref_file, 'text': ref_text, 'language': ref_lang, 'instruct': instruct, 'seed': design_seed, 'metrics': ref_metrics}
        unload_model(design_model)

        say('Loading Qwen3-TTS 1.7B Base for consistent cloning', 45, 100)
        clone_model = load_tts_model(clone_dir)
        prompt_items = clone_model.create_voice_clone_prompt(
            ref_audio=str(Path(OUT) / ref_file),
            ref_text=ref_text,
            x_vector_only_mode=bool(a.get('xVectorOnly', False)),
        )
        total_steps = len(seeds) * len(texts)
        done = 0
        for take_idx, seed in enumerate(seeds):
            for text_idx, line_text in enumerate(texts):
                say(f'Synthesizing cloned take {done + 1}/{total_steps}', 50 + int(45 * done / max(1, total_steps)), 100)
                t_start = time.time()
                set_seed(seed)
                wavs, sr = clone_model.generate_voice_clone(
                    text=line_text, language=language, voice_clone_prompt=prompt_items,
                    non_streaming_mode=non_streaming, **gen_kwargs,
                )
                gen_sec = round(time.time() - t_start, 2)
                stem = f'take_{done + 1}'
                wav_name, export_name, metrics = finalize_clip(wavs[0], sr, OUT, stem, post)
                metrics['generationSeconds'] = gen_sec
                metrics['rtf'] = round(gen_sec / max(metrics['seconds'], 0.01), 2)
                metrics['seed'] = seed
                takes_out.append({'index': done, 'textIndex': text_idx, 'text': line_text, 'file': wav_name, 'exportFile': export_name, 'seed': seed, 'metrics': metrics})
                done += 1
        peak_vram = vram_peak_gb()
        unload_model(clone_model)
    else:
        model_dir = resolve_model_dir(a.get('modelPath'), variant, mode)
        say(f'Loading Qwen3-TTS ({variant.upper()} · {mode})', 10, 100)
        model = load_tts_model(model_dir)
        prompt_items = None
        if mode == 'clone':
            ref_in = Path(IN) / str(a['refAudio'])
            if not ref_in.exists():
                raise FileNotFoundError(f"Reference audio '{a['refAudio']}' was not found in inputs.")
            ref_wav = ensure_mono_24k_wav(ref_in, Path('/tmp') / 'ref_clean.wav')
            say('Encoding voice reference', 25, 100)
            prompt_items = model.create_voice_clone_prompt(
                ref_audio=ref_wav,
                ref_text=str(a.get('refText') or '').strip() or None,
                x_vector_only_mode=bool(a.get('xVectorOnly', False)),
            )

        total_steps = len(seeds) * len(texts)
        done = 0
        for seed in seeds:
            for text_idx, line_text in enumerate(texts):
                say(f'Synthesizing take {done + 1}/{total_steps}', 30 + int(65 * done / max(1, total_steps)), 100)
                t_start = time.time()
                set_seed(seed)
                if mode == 'custom':
                    kwargs = dict(text=line_text, language=language, speaker=str(a['speaker']).strip(), non_streaming_mode=non_streaming, **gen_kwargs)
                    instruct_val = str(a.get('instruct') or '').strip()
                    if instruct_val and variant == '1.7b':
                        kwargs['instruct'] = instruct_val
                    wavs, sr = model.generate_custom_voice(**kwargs)
                elif mode == 'design':
                    wavs, sr = model.generate_voice_design(
                        text=line_text, language=language, instruct=str(a['instruct']).strip(),
                        non_streaming_mode=non_streaming, **gen_kwargs,
                    )
                else:
                    wavs, sr = model.generate_voice_clone(
                        text=line_text, language=language, voice_clone_prompt=prompt_items,
                        non_streaming_mode=non_streaming, **gen_kwargs,
                    )
                gen_sec = round(time.time() - t_start, 2)
                stem = f'take_{done + 1}'
                wav_name, export_name, metrics = finalize_clip(wavs[0], sr, OUT, stem, post)
                metrics['generationSeconds'] = gen_sec
                metrics['rtf'] = round(gen_sec / max(metrics['seconds'], 0.01), 2)
                metrics['seed'] = seed
                takes_out.append({'index': done, 'textIndex': text_idx, 'text': line_text, 'file': wav_name, 'exportFile': export_name, 'seed': seed, 'metrics': metrics})
                done += 1
        peak_vram = vram_peak_gb()
        unload_model(model)

    say('Done', 100, 100)
    result({
        'ok': True,
        'mode': mode,
        'variant': variant,
        'takes': takes_out,
        'voiceReference': voice_ref_info,
        'metrics': {'totalGenerationSeconds': round(time.time() - t0, 2), 'vramPeakGb': peak_vram},
    })


def assemble_timeline(segments, sample_rate=DEFAULT_SAMPLE_RATE, crossfade_ms=0):
    """Assemble [(samples, pause_after_ms, gain_db, meta)] into one mono track + exact cue list."""
    cues = []
    chunks = []
    cursor_samples = 0
    xfade = max(0, int(round((crossfade_ms / 1000.0) * sample_rate)))

    for idx, seg in enumerate(segments):
        arr = np.asarray(seg['samples'], dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        gain_db = float(seg.get('gainDb') or 0.0)
        if abs(gain_db) > 1e-3:
            arr = arr * (10.0 ** (gain_db / 20.0))
        start_sec = cursor_samples / float(sample_rate)
        dur_sec = len(arr) / float(sample_rate)
        cues.append({
            'index': idx,
            'lineId': seg.get('lineId', f'line-{idx + 1}'),
            'speaker': seg.get('speaker', f'Speaker {idx + 1}'),
            'text': seg.get('text', ''),
            'startSec': round(start_sec, 3),
            'endSec': round(start_sec + dur_sec, 3),
            'durationSec': round(dur_sec, 3),
        })
        if chunks and xfade > 0 and len(arr) > xfade and len(chunks[-1]) > xfade and float(seg.get('prevPauseMs') or 0) == 0:
            fade_out = np.linspace(1.0, 0.0, xfade, dtype=np.float32)
            fade_in = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
            chunks[-1][-xfade:] = chunks[-1][-xfade:] * fade_out + arr[:xfade] * fade_in
            chunks.append(arr[xfade:])
            cursor_samples += len(arr) - xfade
        else:
            chunks.append(arr)
            cursor_samples += len(arr)
        pause_ms = max(0, int(seg.get('pauseAfterMs') or 0))
        if pause_ms > 0 and idx < len(segments) - 1:
            gap = np.zeros(int(round((pause_ms / 1000.0) * sample_rate)), dtype=np.float32)
            chunks.append(gap)
            cursor_samples += len(gap)

    combined = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    return combined, cues


def tool_dialogue(a):
    lines = a.get('lines') or []
    if not isinstance(lines, list) or not lines:
        raise ValueError("dialogue needs a non-empty 'lines' list.")
    default_variant = str(a.get('variant') or '1.7b').strip().lower()
    sampling = a.get('sampling') or {}
    post = a.get('postprocess') or {'normalize': 'lufs-16', 'trimSilence': False}
    gen_kwargs = build_generation_kwargs(sampling)
    non_streaming = bool(sampling.get('nonStreamingMode', True))
    base_seed = int(a.get('seed') if a.get('seed') is not None else random.randint(1, 2_147_483_647))
    crossfade_ms = max(0, int(a.get('crossfadeMs') or 0))
    t0 = time.time()

    # Group lines by (model_dir, mode) so each checkpoint is loaded at most once!
    groups = {}
    for idx, line in enumerate(lines):
        mode = str(line.get('mode') or 'custom').strip().lower()
        variant = str(line.get('variant') or default_variant).strip().lower()
        if mode == 'design' and variant == '0.6b':
            variant = '1.7b'
        model_dir = resolve_model_dir(line.get('modelPath'), variant, mode)
        key = (model_dir, mode, variant)
        groups.setdefault(key, []).append((idx, line))

    synthesized = {}
    total = len(lines)
    completed = 0
    for (model_dir, mode, variant), items in groups.items():
        say(f'Loading Qwen3-TTS ({variant.upper()} · {mode})', int(10 + 75 * completed / max(1, total)), 100)
        model = load_tts_model(model_dir)
        prompt_cache = {}
        for idx, line in items:
            say(f'Synthesizing line {completed + 1}/{total}', int(15 + 75 * completed / max(1, total)), 100)
            text = str(line.get('text') or '').strip()
            if not text:
                raise ValueError(f'Dialogue line {idx + 1} has empty text.')
            lang = str(line.get('language') or 'Auto').strip() or 'Auto'
            seed = int(line.get('seed') if line.get('seed') is not None else base_seed + idx)
            set_seed(seed)
            line_kwargs = {**gen_kwargs, **build_generation_kwargs(line.get('sampling'))}
            if mode == 'custom':
                kwargs = dict(text=text, language=lang, speaker=str(line['speaker']).strip(), non_streaming_mode=non_streaming, **line_kwargs)
                instruct = str(line.get('instruct') or '').strip()
                if instruct and variant == '1.7b':
                    kwargs['instruct'] = instruct
                wavs, sr = model.generate_custom_voice(**kwargs)
            elif mode == 'design':
                wavs, sr = model.generate_voice_design(text=text, language=lang, instruct=str(line['instruct']).strip(), non_streaming_mode=non_streaming, **line_kwargs)
            elif mode == 'clone':
                ref_name = str(line['refAudio'])
                ref_text = str(line.get('refText') or '').strip() or None
                xvec = bool(line.get('xVectorOnly', False))
                cache_key = (ref_name, ref_text, xvec)
                if cache_key not in prompt_cache:
                    ref_in = Path(IN) / ref_name
                    if not ref_in.exists():
                        raise FileNotFoundError(f"Reference audio '{ref_name}' for line {idx + 1} is missing.")
                    clean_wav = ensure_mono_24k_wav(ref_in, Path('/tmp') / f'ref_{len(prompt_cache)}.wav')
                    prompt_cache[cache_key] = model.create_voice_clone_prompt(ref_audio=clean_wav, ref_text=ref_text, x_vector_only_mode=xvec)
                wavs, sr = model.generate_voice_clone(text=text, language=lang, voice_clone_prompt=prompt_cache[cache_key], non_streaming_mode=non_streaming, **line_kwargs)
            else:
                raise ValueError(f"Unsupported dialogue line mode '{mode}'.")
            arr = trim_audio_silence(wavs[0], sr, pad_ms=35)
            synthesized[idx] = (arr, sr, seed)
            completed += 1
        peak_vram = vram_peak_gb()
        unload_model(model)

    say('Assembling dialogue scene', 92, 100)
    segments = []
    line_files = []
    prev_pause = 0
    for idx, line in enumerate(lines):
        arr, sr, seed = synthesized[idx]
        line_wav = f'line_{idx + 1}.wav'
        sf.write(Path(OUT) / line_wav, np.clip(arr, -1.0, 1.0), int(sr), subtype='PCM_16')
        line_files.append({'index': idx, 'lineId': line.get('id', f'line-{idx + 1}'), 'file': line_wav, 'seed': seed, 'metrics': measure_audio(arr, sr)})
        pause_ms = int(line.get('pauseAfterMs') if line.get('pauseAfterMs') is not None else 350)
        segments.append({
            'lineId': line.get('id', f'line-{idx + 1}'),
            'speaker': line.get('speakerLabel') or line.get('speaker') or f'Line {idx + 1}',
            'text': str(line.get('text') or '').strip(),
            'samples': arr,
            'gainDb': float(line.get('gainDb') or 0.0),
            'pauseAfterMs': pause_ms,
            'prevPauseMs': prev_pause,
        })
        prev_pause = pause_ms

    combined, cues = assemble_timeline(segments, DEFAULT_SAMPLE_RATE, crossfade_ms=crossfade_ms)
    scene_file, export_file, scene_metrics = finalize_clip(combined, DEFAULT_SAMPLE_RATE, OUT, 'scene', post)
    scene_metrics['generationSeconds'] = round(time.time() - t0, 2)
    scene_metrics['rtf'] = round(scene_metrics['generationSeconds'] / max(scene_metrics['seconds'], 0.01), 2)
    scene_metrics['vramPeakGb'] = peak_vram
    say('Done', 100, 100)
    result({
        'ok': True,
        'file': scene_file,
        'exportFile': export_file,
        'cues': cues,
        'lines': line_files,
        'metrics': scene_metrics,
    })


def tool_analyze(a):
    in_name = str(a.get('input') or '')
    src = Path(IN) / in_name
    if not in_name or not src.exists():
        raise FileNotFoundError(f"Audio file '{in_name}' is not in the job inputs.")
    say('Analyzing audio', 20, 100)
    out_wav = Path(OUT) / 'normalized.wav'
    ensure_mono_24k_wav(src, out_wav)
    samples, sr = sf.read(out_wav, dtype='float32')
    metrics = measure_audio(samples, sr)
    lufs = measure_ebur128_lufs(out_wav)
    if lufs is not None:
        metrics['lufs'] = lufs
    say('Done', 100, 100)
    result({'ok': True, 'file': out_wav.name, 'metrics': metrics})


def tool_postprocess(a):
    op = str(a.get('op') or 'process').strip().lower()
    post = a.get('postprocess') or {}
    if op == 'stitch':
        clips = a.get('clips') or []
        if not clips:
            raise ValueError("stitch needs at least one clip in 'clips'.")
        say('Stitching clips', 30, 100)
        segments = []
        prev_pause = 0
        for idx, entry in enumerate(clips):
            src = Path(IN) / str(entry['input'])
            if not src.exists():
                raise FileNotFoundError(f"Input clip '{entry['input']}' is missing.")
            clean = ensure_mono_24k_wav(src, Path('/tmp') / f'stitch_{idx}.wav')
            data, sr = sf.read(clean, dtype='float32')
            if data.ndim > 1:
                data = data.mean(axis=1)
            start_s = float(entry.get('trimStartSec') or 0.0)
            end_s = entry.get('trimEndSec')
            s_i = max(0, int(round(start_s * sr)))
            e_i = len(data) if end_s is None else min(len(data), int(round(float(end_s) * sr)))
            data = data[s_i:max(s_i, e_i)]
            pause_ms = int(entry.get('pauseAfterMs') if entry.get('pauseAfterMs') is not None else 250)
            segments.append({
                'lineId': entry.get('id', f'clip-{idx + 1}'),
                'speaker': entry.get('label', f'Clip {idx + 1}'),
                'text': entry.get('text', ''),
                'samples': data,
                'gainDb': float(entry.get('gainDb') or 0.0),
                'pauseAfterMs': pause_ms,
                'prevPauseMs': prev_pause,
            })
            prev_pause = pause_ms
        combined, cues = assemble_timeline(segments, DEFAULT_SAMPLE_RATE, crossfade_ms=int(a.get('crossfadeMs') or 0))
        out_wav, export_file, metrics = finalize_clip(combined, DEFAULT_SAMPLE_RATE, OUT, 'stitched', post)
        say('Done', 100, 100)
        result({'ok': True, 'file': out_wav, 'exportFile': export_file, 'cues': cues, 'metrics': metrics})
        return

    src = Path(IN) / str(a.get('input') or '')
    if not src.exists():
        raise FileNotFoundError(f"Input audio '{a.get('input')}' is missing.")
    say('Processing audio', 30, 100)
    clean = ensure_mono_24k_wav(src, Path('/tmp') / 'proc_in.wav')
    data, sr = sf.read(clean, dtype='float32')
    if data.ndim > 1:
        data = data.mean(axis=1)
    start_s = float(a.get('trimStartSec') or 0.0)
    end_s = a.get('trimEndSec')
    s_i = max(0, int(round(start_s * sr)))
    e_i = len(data) if end_s is None else min(len(data), int(round(float(end_s) * sr)))
    data = data[s_i:max(s_i, e_i)]
    out_wav, export_file, metrics = finalize_clip(data, sr, OUT, 'processed', post)
    say('Done', 100, 100)
    result({'ok': True, 'file': out_wav, 'exportFile': export_file, 'metrics': metrics})


def tool_tokenize(a):
    import torch
    from qwen_tts import Qwen3TTSTokenizer
    src = Path(IN) / str(a.get('input') or '')
    if not src.exists():
        raise FileNotFoundError(f"Input audio '{a.get('input')}' is missing.")
    tok_dir = resolve_model_dir(a.get('tokenizerPath') or DEFAULT_TOKENIZER_PATH, '1.7b', 'custom')
    say('Loading Qwen3-TTS Tokenizer 12Hz', 15, 100)
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    tokenizer = Qwen3TTSTokenizer.from_pretrained(tok_dir, device_map=dev)
    clean = ensure_mono_24k_wav(src, Path('/tmp') / 'tok_in.wav')
    say('Encoding & decoding 12Hz speech codes', 50, 100)
    t0 = time.time()
    encoded = tokenizer.encode(clean)
    wavs, sr = tokenizer.decode(encoded)
    took = round(time.time() - t0, 2)
    out_wav, _, metrics = finalize_clip(wavs[0], sr, OUT, 'decoded', {'normalize': 'none'})
    frames = int(encoded.audio_codes[0].shape[0]) if hasattr(encoded, 'audio_codes') and encoded.audio_codes else 0
    codebooks = int(encoded.audio_codes[0].shape[1]) if hasattr(encoded, 'audio_codes') and encoded.audio_codes and len(encoded.audio_codes[0].shape) > 1 else 16
    metrics['generationSeconds'] = took
    metrics['frames'] = frames
    metrics['codebooks'] = codebooks
    metrics['frameRateHz'] = round(frames / max(metrics['seconds'], 0.01), 2) if frames else 12.5
    say('Done', 100, 100)
    result({'ok': True, 'file': out_wav, 'metrics': metrics})


if __name__ == '__main__':
    main({
        'generate': tool_generate,
        'dialogue': tool_dialogue,
        'analyze': tool_analyze,
        'postprocess': tool_postprocess,
        'tokenize': tool_tokenize,
    })
