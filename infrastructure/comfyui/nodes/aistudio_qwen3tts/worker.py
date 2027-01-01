"""
Isolated Qwen3-TTS worker executed by `/opt/qwen3tts-venv/bin/python` inside ComfyUI.
Runs with Qwen3-TTS's exact upstream-pinned stack (`qwen-tts==0.1.1`, `transformers==4.57.3`,
`accelerate==1.12.0`) while inheriting PyTorch + CUDA from the base image's system site-packages.
When this process exits, 100% of its VRAM is returned cleanly to ComfyUI's GPU.
"""
import gc
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

MODELS_ROOT = Path('/models')
DEFAULT_SAMPLE_RATE = 24000
WAVEFORM_BINS = 128

DEFAULT_MODELS = {
    ('1.7b', 'design'): 'tts/qwen3-tts/Qwen3-TTS-12Hz-1.7B-VoiceDesign',
    ('1.7b', 'custom'): 'tts/qwen3-tts/Qwen3-TTS-12Hz-1.7B-CustomVoice',
    ('1.7b', 'clone'): 'tts/qwen3-tts/Qwen3-TTS-12Hz-1.7B-Base',
    ('0.6b', 'custom'): 'tts/qwen3-tts/Qwen3-TTS-12Hz-0.6B-CustomVoice',
    ('0.6b', 'clone'): 'tts/qwen3-tts/Qwen3-TTS-12Hz-0.6B-Base',
}
DEFAULT_TOKENIZER_PATH = 'audio_encoders/Qwen3-TTS-Tokenizer-12Hz'


def say(stage, value, maximum=100):
    print('@@' + json.dumps({'stage': stage, 'value': int(value), 'max': int(maximum)}), flush=True)


def set_seed(seed):
    import torch
    seed = int(seed) & 0x7FFFFFFF
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def resolve_model_dir(explicit_path, variant, mode):
    rel = (explicit_path or '').strip().lstrip('/')
    if not rel:
        rel = DEFAULT_MODELS.get((variant, mode), '')
    if not rel:
        raise ValueError(f"No default Qwen3-TTS model for variant='{variant}', mode='{mode}'.")
    candidate = MODELS_ROOT / rel
    if candidate.is_dir():
        return str(candidate)
    if candidate.is_file():
        return str(candidate.parent)
    raise FileNotFoundError(
        f"Qwen3-TTS model folder not found at '/models/{rel}'. Download it via Weightroom first."
    )


def compute_peaks(samples, bins=WAVEFORM_BINS):
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    n = len(arr)
    if n == 0:
        return [0.0] * bins
    peaks = []
    for i in range(bins):
        lo = int((i * n) / bins)
        hi = max(lo + 1, int(((i + 1) * n) / bins))
        chunk = arr[lo:hi]
        peaks.append(round(float(np.max(np.abs(chunk))) if len(chunk) else 0.0, 4))
    return peaks


def measure_audio(samples, sample_rate):
    arr = np.asarray(samples, dtype=np.float32)
    channels = 1 if arr.ndim == 1 else int(arr.shape[1])
    mono = arr if arr.ndim == 1 else arr.mean(axis=1)
    n = len(mono)
    seconds = float(n) / float(sample_rate) if sample_rate > 0 else 0.0
    if n == 0:
        return {
            'seconds': 0.0, 'sampleRate': int(sample_rate), 'channels': channels,
            'peakDbfs': -96.0, 'rmsDbfs': -96.0, 'lufs': -96.0,
            'leadingSilenceMs': 0, 'trailingSilenceMs': 0, 'clippedSamples': 0,
            'peaks': [0.0] * WAVEFORM_BINS,
        }
    abs_arr = np.abs(mono)
    peak = float(np.max(abs_arr))
    rms = float(np.sqrt(np.mean(mono * mono)))
    peak_dbfs = round(20.0 * np.log10(max(peak, 1e-5)), 2)
    rms_dbfs = round(20.0 * np.log10(max(rms, 1e-5)), 2)
    clipped = int(np.sum(abs_arr >= 0.995))
    active = np.where(abs_arr > (10.0 ** (-45.0 / 20.0)))[0]
    if len(active) == 0:
        lead_ms, trail_ms = int(round(seconds * 1000)), 0
    else:
        lead_ms = int(round((int(active[0]) / float(sample_rate)) * 1000))
        trail_ms = int(round(((n - 1 - int(active[-1])) / float(sample_rate)) * 1000))
    return {
        'seconds': round(seconds, 3), 'sampleRate': int(sample_rate), 'channels': channels,
        'peakDbfs': peak_dbfs, 'rmsDbfs': rms_dbfs, 'lufs': round(rms_dbfs - 0.7, 2),
        'leadingSilenceMs': lead_ms, 'trailingSilenceMs': trail_ms, 'clippedSamples': clipped,
        'peaks': compute_peaks(mono),
    }


def trim_silence(samples, sample_rate, pad_ms=40):
    arr = np.asarray(samples, dtype=np.float32)
    mono = arr if arr.ndim == 1 else arr.mean(axis=1)
    active = np.where(np.abs(mono) > (10.0 ** (-45.0 / 20.0)))[0]
    if len(active) == 0:
        return arr
    pad = int(round((pad_ms / 1000.0) * sample_rate))
    return arr[max(0, int(active[0]) - pad):min(len(arr), int(active[-1]) + 1 + pad)]


def ffmpeg_available():
    return shutil.which('ffmpeg') is not None


def ensure_mono_24k_wav(src_path, dst_wav):
    if ffmpeg_available():
        cmd = ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-i', str(src_path), '-ar', str(DEFAULT_SAMPLE_RATE), '-ac', '1', '-c:a', 'pcm_s16le', str(dst_wav)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode == 0:
            return str(dst_wav)
    data, sr = sf.read(str(src_path), dtype='float32')
    if data.ndim > 1:
        data = data.mean(axis=1)
    sf.write(str(dst_wav), np.clip(data, -1.0, 1.0), int(sr), subtype='PCM_16')
    return str(dst_wav)


def finalize_clip(samples, sr, out_dir, stem, post):
    post = post or {}
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if post.get('trimSilence'):
        arr = trim_silence(arr, sr)
    wav_path = Path(out_dir) / f'{stem}.wav'
    sf.write(wav_path, np.clip(arr, -1.0, 1.0), int(sr), subtype='PCM_16')

    normalize = str(post.get('normalize') or 'lufs-16').lower()
    speed = float(post.get('speed') or 1.0)
    fade_in = max(0, int(post.get('fadeInMs') or 0))
    fade_out = max(0, int(post.get('fadeOutMs') or 0))
    export_fmt = str(post.get('exportFormat') or 'wav').lower()

    if ffmpeg_available():
        filters = []
        if abs(speed - 1.0) > 1e-3:
            filters.append(f'atempo={max(0.5, min(2.0, speed)):.4f}')
        if fade_in > 0:
            filters.append(f'afade=t=in:st=0:d={fade_in / 1000.0:.3f}')
        if fade_out > 0 and len(arr) > 0:
            dur = (len(arr) / float(sr)) / max(0.5, min(2.0, speed))
            filters.append(f'afade=t=out:st={max(0.0, dur - fade_out / 1000.0):.3f}:d={fade_out / 1000.0:.3f}')
        if normalize == 'lufs-16':
            filters.append('loudnorm=I=-16:TP=-1.5:LRA=11')
        elif normalize == 'lufs-14':
            filters.append('loudnorm=I=-14:TP=-1.0:LRA=11')
        elif normalize == 'peak':
            filters.append('dynaudnorm=p=0.89:m=1.0')
        if filters:
            tmp_wav = Path(out_dir) / f'{stem}.proc.wav'
            proc = subprocess.run(
                ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-i', str(wav_path), '-af', ','.join(filters), '-ar', str(DEFAULT_SAMPLE_RATE), '-ac', '1', '-c:a', 'pcm_s16le', str(tmp_wav)],
                capture_output=True, text=True, timeout=120,
            )
            if proc.returncode == 0 and tmp_wav.exists():
                tmp_wav.replace(wav_path)
            elif tmp_wav.exists():
                tmp_wav.unlink()

    final_samples, final_sr = sf.read(wav_path, dtype='float32')
    metrics = measure_audio(final_samples, final_sr)

    export_name = None
    if export_fmt in ('mp3', 'flac', 'ogg', 'm4a') and ffmpeg_available():
        exp_path = Path(out_dir) / f'{stem}.{export_fmt}'
        codec = {
            'mp3': ['-c:a', 'libmp3lame', '-b:a', '192k'],
            'flac': ['-c:a', 'flac'],
            'ogg': ['-c:a', 'libvorbis', '-q:a', '6'],
            'm4a': ['-c:a', 'aac', '-b:a', '192k'],
        }[export_fmt]
        proc = subprocess.run(['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-i', str(wav_path), *codec, str(exp_path)], capture_output=True, text=True, timeout=120)
        if proc.returncode == 0 and exp_path.exists():
            export_name = exp_path.name
    return wav_path.name, export_name, metrics


def build_gen_kwargs(sampling):
    s = sampling or {}
    out = {}
    for src, dst, cast in (
        ('doSample', 'do_sample', bool), ('temperature', 'temperature', float), ('topK', 'top_k', int),
        ('topP', 'top_p', float), ('repetitionPenalty', 'repetition_penalty', float),
        ('subtalkerDoSample', 'subtalker_dosample', bool), ('subtalkerTopK', 'subtalker_top_k', int),
        ('subtalkerTopP', 'subtalker_top_p', float), ('subtalkerTemperature', 'subtalker_temperature', float),
        ('maxNewTokens', 'max_new_tokens', int),
    ):
        if s.get(src) is not None:
            out[dst] = cast(s[src])
    return out


def load_tts_model(model_dir):
    import torch
    from qwen_tts import Qwen3TTSModel
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    try:
        return Qwen3TTSModel.from_pretrained(model_dir, device_map=dev, dtype=dtype, attn_implementation='sdpa')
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
    return round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0


def assemble_timeline(segments, sample_rate=DEFAULT_SAMPLE_RATE, crossfade_ms=0):
    cues, chunks = [], []
    cursor = 0
    xfade = max(0, int(round((crossfade_ms / 1000.0) * sample_rate)))
    for idx, seg in enumerate(segments):
        arr = np.asarray(seg['samples'], dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        gain_db = float(seg.get('gainDb') or 0.0)
        if abs(gain_db) > 1e-3:
            arr = arr * (10.0 ** (gain_db / 20.0))
        start_s = cursor / float(sample_rate)
        dur_s = len(arr) / float(sample_rate)
        cues.append({
            'index': idx, 'lineId': seg.get('lineId', f'line-{idx + 1}'),
            'speaker': seg.get('speaker', f'Speaker {idx + 1}'), 'text': seg.get('text', ''),
            'startSec': round(start_s, 3), 'endSec': round(start_s + dur_s, 3), 'durationSec': round(dur_s, 3),
        })
        if chunks and xfade > 0 and len(arr) > xfade and len(chunks[-1]) > xfade and float(seg.get('prevPauseMs') or 0) == 0:
            chunks[-1][-xfade:] = chunks[-1][-xfade:] * np.linspace(1.0, 0.0, xfade, dtype=np.float32) + arr[:xfade] * np.linspace(0.0, 1.0, xfade, dtype=np.float32)
            chunks.append(arr[xfade:])
            cursor += len(arr) - xfade
        else:
            chunks.append(arr)
            cursor += len(arr)
        pause_ms = max(0, int(seg.get('pauseAfterMs') or 0))
        if pause_ms > 0 and idx < len(segments) - 1:
            gap = np.zeros(int(round((pause_ms / 1000.0) * sample_rate)), dtype=np.float32)
            chunks.append(gap)
            cursor += len(gap)
    return (np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)), cues


def run_generate(a, resolve_in, out_dir, tmp_dir):
    mode = str(a.get('mode') or 'custom').lower()
    variant = str(a.get('variant') or '1.7b').lower()
    language = str(a.get('language') or 'Auto')
    sampling = a.get('sampling') or {}
    post = a.get('postprocess') or {}
    gen_kwargs = build_gen_kwargs(sampling)
    non_streaming = bool(sampling.get('nonStreamingMode', True))
    base_seed = int(a['seed']) if a.get('seed') is not None else random.randint(1, 2_147_483_647)
    count = max(1, min(8, int(a.get('count') or 1)))
    seeds = [base_seed + i for i in range(count)]
    texts = [str(t).strip() for t in (a.get('texts') or []) if str(t).strip()] or [str(a.get('text') or '').strip()]
    t0 = time.time()
    takes_out, voice_ref = [], None

    if mode == 'design-clone':
        design_dir = resolve_model_dir(a.get('designModelPath') or a.get('modelPath'), '1.7b', 'design')
        clone_dir = resolve_model_dir(a.get('cloneModelPath'), '1.7b', 'clone')
        ref_text = str(a.get('refText') or texts[0]).strip()
        ref_lang = str(a.get('refLanguage') or language)
        instruct = str(a.get('instruct') or '').strip()
        d_seed = int(a['designSeed']) if a.get('designSeed') is not None else seeds[0]
        say('Loading Qwen3-TTS 1.7B VoiceDesign', 10)
        dm = load_tts_model(design_dir)
        say('Designing voice reference', 25)
        set_seed(d_seed)
        ref_wavs, ref_sr = dm.generate_voice_design(text=ref_text, language=ref_lang, instruct=instruct, non_streaming_mode=non_streaming, **gen_kwargs)
        ref_file, _, ref_metrics = finalize_clip(ref_wavs[0], ref_sr, out_dir, 'voice_reference', {'trimSilence': True, 'normalize': 'peak'})
        voice_ref = {'file': ref_file, 'text': ref_text, 'language': ref_lang, 'instruct': instruct, 'seed': d_seed, 'metrics': ref_metrics}
        unload_model(dm)
        say('Loading Qwen3-TTS 1.7B Base for consistent cloning', 45)
        cm = load_tts_model(clone_dir)
        prompt_items = cm.create_voice_clone_prompt(ref_audio=str(out_dir / ref_file), ref_text=ref_text, x_vector_only_mode=bool(a.get('xVectorOnly', False)))
        total = len(seeds) * len(texts)
        done = 0
        for seed in seeds:
            for ti, line_text in enumerate(texts):
                say(f'Synthesizing take {done + 1}/{total}', 50 + int(45 * done / max(1, total)))
                ts = time.time()
                set_seed(seed)
                wavs, sr = cm.generate_voice_clone(text=line_text, language=language, voice_clone_prompt=prompt_items, non_streaming_mode=non_streaming, **gen_kwargs)
                gen_s = round(time.time() - ts, 2)
                wn, en, m = finalize_clip(wavs[0], sr, out_dir, f'take_{done + 1}', post)
                m['generationSeconds'], m['rtf'] = gen_s, round(gen_s / max(m['seconds'], 0.01), 2)
                takes_out.append({'index': done, 'textIndex': ti, 'text': line_text, 'file': wn, 'exportFile': en, 'seed': seed, 'metrics': m})
                done += 1
        peak_vram = vram_peak_gb()
        unload_model(cm)
    else:
        model_dir = resolve_model_dir(a.get('modelPath'), variant, mode)
        say(f'Loading Qwen3-TTS ({variant.upper()} · {mode})', 15)
        model = load_tts_model(model_dir)
        prompt_items = None
        if mode == 'clone':
            say('Encoding voice clone reference', 25)
            ref_wav = ensure_mono_24k_wav(resolve_in(str(a['refAudio'])), tmp_dir / 'ref.wav')
            prompt_items = model.create_voice_clone_prompt(ref_audio=ref_wav, ref_text=str(a.get('refText') or '').strip() or None, x_vector_only_mode=bool(a.get('xVectorOnly', False)))
        total = len(seeds) * len(texts)
        done = 0
        for seed in seeds:
            for ti, line_text in enumerate(texts):
                say(f'Synthesizing take {done + 1}/{total}', 30 + int(65 * done / max(1, total)))
                ts = time.time()
                set_seed(seed)
                if mode == 'custom':
                    kw = dict(text=line_text, language=language, speaker=str(a['speaker']).strip(), non_streaming_mode=non_streaming, **gen_kwargs)
                    inst = str(a.get('instruct') or '').strip()
                    if inst and variant == '1.7b':
                        kw['instruct'] = inst
                    wavs, sr = model.generate_custom_voice(**kw)
                elif mode == 'design':
                    wavs, sr = model.generate_voice_design(text=line_text, language=language, instruct=str(a['instruct']).strip(), non_streaming_mode=non_streaming, **gen_kwargs)
                else:
                    wavs, sr = model.generate_voice_clone(text=line_text, language=language, voice_clone_prompt=prompt_items, non_streaming_mode=non_streaming, **gen_kwargs)
                gen_s = round(time.time() - ts, 2)
                wn, en, m = finalize_clip(wavs[0], sr, out_dir, f'take_{done + 1}', post)
                m['generationSeconds'], m['rtf'] = gen_s, round(gen_s / max(m['seconds'], 0.01), 2)
                takes_out.append({'index': done, 'textIndex': ti, 'text': line_text, 'file': wn, 'exportFile': en, 'seed': seed, 'metrics': m})
                done += 1
        peak_vram = vram_peak_gb()
        unload_model(model)
    return {'ok': True, 'mode': mode, 'variant': variant, 'takes': takes_out, 'voiceReference': voice_ref, 'metrics': {'totalGenerationSeconds': round(time.time() - t0, 2), 'vramPeakGb': peak_vram}}


def run_dialogue(a, resolve_in, out_dir, tmp_dir):
    lines = a.get('lines') or []
    default_variant = str(a.get('variant') or '1.7b').lower()
    sampling = a.get('sampling') or {}
    post = a.get('postprocess') or {'normalize': 'lufs-16', 'trimSilence': False}
    gen_kwargs = build_gen_kwargs(sampling)
    non_streaming = bool(sampling.get('nonStreamingMode', True))
    base_seed = int(a['seed']) if a.get('seed') is not None else random.randint(1, 2_147_483_647)
    t0 = time.time()
    groups = {}
    for idx, line in enumerate(lines):
        mode = str(line.get('mode') or 'custom').lower()
        variant = '1.7b' if (mode == 'design' and str(line.get('variant') or default_variant).lower() == '0.6b') else str(line.get('variant') or default_variant).lower()
        groups.setdefault((resolve_model_dir(line.get('modelPath'), variant, mode), mode, variant), []).append((idx, line))
    synthesized, total, completed, peak_vram = {}, len(lines), 0, 0.0
    for (model_dir, mode, variant), items in groups.items():
        say(f'Loading Qwen3-TTS ({variant.upper()} · {mode})', 10 + int(80 * completed / max(1, total)))
        model = load_tts_model(model_dir)
        cache = {}
        for idx, line in items:
            say(f'Synthesizing line {completed + 1}/{total}', 15 + int(75 * completed / max(1, total)))
            seed = int(line['seed']) if line.get('seed') is not None else base_seed + idx
            set_seed(seed)
            lkw = {**gen_kwargs, **build_gen_kwargs(line.get('sampling'))}
            lang = str(line.get('language') or 'Auto')
            text = str(line.get('text') or '').strip()
            if mode == 'custom':
                kw = dict(text=text, language=lang, speaker=str(line['speaker']).strip(), non_streaming_mode=non_streaming, **lkw)
                inst = str(line.get('instruct') or '').strip()
                if inst and variant == '1.7b':
                    kw['instruct'] = inst
                wavs, sr = model.generate_custom_voice(**kw)
            elif mode == 'design':
                wavs, sr = model.generate_voice_design(text=text, language=lang, instruct=str(line['instruct']).strip(), non_streaming_mode=non_streaming, **lkw)
            else:
                ref_name = str(line['refAudio'])
                ref_text = str(line.get('refText') or '').strip() or None
                xvec = bool(line.get('xVectorOnly', False))
                ck = (ref_name, ref_text, xvec)
                if ck not in cache:
                    clean = ensure_mono_24k_wav(resolve_in(ref_name), tmp_dir / f'ref_{len(cache)}.wav')
                    cache[ck] = model.create_voice_clone_prompt(ref_audio=clean, ref_text=ref_text, x_vector_only_mode=xvec)
                wavs, sr = model.generate_voice_clone(text=text, language=lang, voice_clone_prompt=cache[ck], non_streaming_mode=non_streaming, **lkw)
            synthesized[idx] = (trim_silence(wavs[0], sr, pad_ms=35), sr, seed)
            completed += 1
        peak_vram = max(peak_vram, vram_peak_gb())
        unload_model(model)
    say('Assembling dialogue scene', 92)
    segments, line_files, prev_pause = [], [], 0
    for idx, line in enumerate(lines):
        arr, sr, seed = synthesized[idx]
        lw = f'line_{idx + 1}.wav'
        sf.write(out_dir / lw, np.clip(arr, -1.0, 1.0), int(sr), subtype='PCM_16')
        line_files.append({'index': idx, 'lineId': line.get('id', f'line-{idx + 1}'), 'file': lw, 'seed': seed, 'metrics': measure_audio(arr, sr)})
        pm = int(line.get('pauseAfterMs') if line.get('pauseAfterMs') is not None else 350)
        segments.append({'lineId': line.get('id', f'line-{idx + 1}'), 'speaker': line.get('speakerLabel') or line.get('speaker') or f'Line {idx + 1}', 'text': str(line.get('text') or '').strip(), 'samples': arr, 'gainDb': float(line.get('gainDb') or 0.0), 'pauseAfterMs': pm, 'prevPauseMs': prev_pause})
        prev_pause = pm
    combined, cues = assemble_timeline(segments, DEFAULT_SAMPLE_RATE, crossfade_ms=max(0, int(a.get('crossfadeMs') or 0)))
    sf_name, ef_name, sm = finalize_clip(combined, DEFAULT_SAMPLE_RATE, out_dir, 'scene', post)
    sm['generationSeconds'] = round(time.time() - t0, 2)
    sm['rtf'] = round(sm['generationSeconds'] / max(sm['seconds'], 0.01), 2)
    sm['vramPeakGb'] = peak_vram
    return {'ok': True, 'file': sf_name, 'exportFile': ef_name, 'cues': cues, 'lines': line_files, 'metrics': sm}


def run_postprocess(a, resolve_in, out_dir, tmp_dir):
    op = str(a.get('op') or 'process').lower()
    post = a.get('postprocess') or {}
    if op == 'stitch':
        say('Stitching clips', 35)
        segments, prev_pause = [], 0
        for idx, entry in enumerate(a.get('clips') or []):
            clean = ensure_mono_24k_wav(resolve_in(str(entry['input'])), tmp_dir / f's_{idx}.wav')
            data, sr = sf.read(clean, dtype='float32')
            if data.ndim > 1:
                data = data.mean(axis=1)
            s_i = max(0, int(round(float(entry.get('trimStartSec') or 0.0) * sr)))
            e_i = len(data) if entry.get('trimEndSec') is None else min(len(data), int(round(float(entry['trimEndSec']) * sr)))
            pm = int(entry.get('pauseAfterMs') if entry.get('pauseAfterMs') is not None else 250)
            segments.append({'lineId': entry.get('id', f'clip-{idx + 1}'), 'speaker': entry.get('label', f'Clip {idx + 1}'), 'text': entry.get('text', ''), 'samples': data[s_i:max(s_i, e_i)], 'gainDb': float(entry.get('gainDb') or 0.0), 'pauseAfterMs': pm, 'prevPauseMs': prev_pause})
            prev_pause = pm
        combined, cues = assemble_timeline(segments, DEFAULT_SAMPLE_RATE, crossfade_ms=int(a.get('crossfadeMs') or 0))
        wn, en, m = finalize_clip(combined, DEFAULT_SAMPLE_RATE, out_dir, 'stitched', post)
        return {'ok': True, 'file': wn, 'exportFile': en, 'cues': cues, 'metrics': m}
    say('Processing audio', 35)
    clean = ensure_mono_24k_wav(resolve_in(str(a['input'])), tmp_dir / 'proc.wav')
    data, sr = sf.read(clean, dtype='float32')
    if data.ndim > 1:
        data = data.mean(axis=1)
    s_i = max(0, int(round(float(a.get('trimStartSec') or 0.0) * sr)))
    e_i = len(data) if a.get('trimEndSec') is None else min(len(data), int(round(float(a['trimEndSec']) * sr)))
    wn, en, m = finalize_clip(data[s_i:max(s_i, e_i)], sr, out_dir, 'processed', post)
    return {'ok': True, 'file': wn, 'exportFile': en, 'metrics': m}


def run_analyze(a, resolve_in, out_dir):
    say('Analyzing audio', 35)
    out_wav = out_dir / 'normalized.wav'
    ensure_mono_24k_wav(resolve_in(str(a['input'])), out_wav)
    data, sr = sf.read(out_wav, dtype='float32')
    return {'ok': True, 'file': out_wav.name, 'metrics': measure_audio(data, sr)}


def run_tokenize(a, resolve_in, out_dir, tmp_dir):
    import torch
    from qwen_tts import Qwen3TTSTokenizer
    tok_dir = resolve_model_dir(a.get('tokenizerPath') or DEFAULT_TOKENIZER_PATH, '1.7b', 'custom')
    say('Loading Qwen3-TTS Tokenizer 12Hz', 20)
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    tokenizer = Qwen3TTSTokenizer.from_pretrained(tok_dir, device_map=dev)
    clean = ensure_mono_24k_wav(resolve_in(str(a['input'])), tmp_dir / 'tok.wav')
    say('Encoding & decoding 12Hz speech codes', 55)
    t0 = time.time()
    enc = tokenizer.encode(clean)
    wavs, sr = tokenizer.decode(enc)
    wn, _, m = finalize_clip(wavs[0], sr, out_dir, 'decoded', {'normalize': 'none'})
    frames = int(enc.audio_codes[0].shape[0]) if hasattr(enc, 'audio_codes') and enc.audio_codes else 0
    codebooks = int(enc.audio_codes[0].shape[1]) if hasattr(enc, 'audio_codes') and enc.audio_codes and len(enc.audio_codes[0].shape) > 1 else 16
    m['generationSeconds'] = round(time.time() - t0, 2)
    m['frames'], m['codebooks'] = frames, codebooks
    m['frameRateHz'] = round(frames / max(m['seconds'], 0.01), 2) if frames else 12.5
    return {'ok': True, 'file': wn, 'metrics': m}


def main():
    job_spec = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    tool = job_spec['tool']
    args = job_spec['args']
    out_dir = Path(job_spec['out_dir'])
    input_paths = job_spec.get('input_paths') or {}

    def resolve_in(logical_name):
        p = input_paths.get(logical_name)
        if not p or not Path(p).exists():
            raise FileNotFoundError(f"Uploaded audio '{logical_name}' not found.")
        return Path(p)

    with tempfile.TemporaryDirectory(prefix='qwen3tts_') as tmp:
        tmp_dir = Path(tmp)
        if tool == 'generate':
            payload = run_generate(args, resolve_in, out_dir, tmp_dir)
        elif tool == 'dialogue':
            payload = run_dialogue(args, resolve_in, out_dir, tmp_dir)
        elif tool == 'postprocess':
            payload = run_postprocess(args, resolve_in, out_dir, tmp_dir)
        elif tool == 'analyze':
            payload = run_analyze(args, resolve_in, out_dir)
        elif tool == 'tokenize':
            payload = run_tokenize(args, resolve_in, out_dir, tmp_dir)
        else:
            raise ValueError(f"Unknown Qwen3-TTS tool '{tool}'.")

    (out_dir / 'result.json').write_text(json.dumps(payload), encoding='utf-8')
    say('Done', 100)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr, flush=True)
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
