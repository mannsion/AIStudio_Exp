import type { SoundAcousticMetrics } from '../contracts/types'

/**
 * Pure TypeScript RIFF/WAVE parser, PCM16 encoder and deterministic acoustic analyzer.
 * Used for zero-GPU WAV inspection (uploaded/recorded reference audio, tests, and fallback analysis)
 * so every audio file in AIStudio Sound immediately has real duration, LUFS/RMS/peak and 128-bin waveform peaks.
 */

export const WAVEFORM_BINS = 128

const readFourCC = (bytes: Uint8Array, at: number) =>
  String.fromCharCode(bytes[at]!, bytes[at + 1]!, bytes[at + 2]!, bytes[at + 3]!)

export type DecodedWav = {
  sampleRate: number
  channels: number
  bitsPerSample: number
  samples: Float32Array
}

/** Decode PCM16 / PCM24 / PCM32 / IEEE Float32 RIFF WAV bytes into mono Float32Array in [-1, 1]. */
export function decodeWav(bytes: Uint8Array): DecodedWav | null {
  if (bytes.byteLength < 44) return null
  if (readFourCC(bytes, 0) !== 'RIFF' || readFourCC(bytes, 8) !== 'WAVE') return null
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  let offset = 12
  let audioFormat = 0
  let channels = 0
  let sampleRate = 0
  let bitsPerSample = 0
  let dataOffset = -1
  let dataSize = 0

  while (offset + 8 <= bytes.byteLength) {
    const id = readFourCC(bytes, offset)
    const size = view.getUint32(offset + 4, true)
    const body = offset + 8
    if (id === 'fmt ' && body + 16 <= bytes.byteLength) {
      audioFormat = view.getUint16(body, true)
      channels = view.getUint16(body + 2, true)
      sampleRate = view.getUint32(body + 4, true)
      bitsPerSample = view.getUint16(body + 14, true)
    } else if (id === 'data') {
      dataOffset = body
      dataSize = Math.min(size, bytes.byteLength - body)
      break
    }
    offset = body + size + (size % 2)
  }

  if (dataOffset < 0 || !channels || !sampleRate || !bitsPerSample) return null
  if (audioFormat !== 1 && audioFormat !== 3) return null
  const bytesPerSample = bitsPerSample / 8
  if (!Number.isInteger(bytesPerSample) || bytesPerSample < 1) return null
  const frameBytes = bytesPerSample * channels
  const frames = Math.floor(dataSize / frameBytes)
  const mono = new Float32Array(frames)

  for (let i = 0; i < frames; i++) {
    let sum = 0
    for (let ch = 0; ch < channels; ch++) {
      const at = dataOffset + i * frameBytes + ch * bytesPerSample
      let sample = 0
      if (audioFormat === 3 && bitsPerSample === 32) {
        sample = view.getFloat32(at, true)
      } else if (bitsPerSample === 16) {
        sample = view.getInt16(at, true) / 32768
      } else if (bitsPerSample === 8) {
        sample = (bytes[at]! - 128) / 128
      } else if (bitsPerSample === 24) {
        const raw = bytes[at]! | (bytes[at + 1]! << 8) | (bytes[at + 2]! << 16)
        sample = (raw & 0x800000 ? raw | ~0xffffff : raw) / 8388608
      } else if (bitsPerSample === 32) {
        sample = view.getInt32(at, true) / 2147483648
      }
      sum += sample
    }
    mono[i] = sum / channels
  }
  return { sampleRate, channels, bitsPerSample, samples: mono }
}

/** Encode mono float samples in [-1, 1] as canonical PCM16 WAV bytes. */
export function encodeWavPcm16(samples: Float32Array, sampleRate = 24000): Uint8Array {
  const dataBytes = samples.length * 2
  const buf = new ArrayBuffer(44 + dataBytes)
  const view = new DataView(buf)
  const out = new Uint8Array(buf)
  const write = (at: number, text: string) => { for (let i = 0; i < text.length; i++) out[at + i] = text.charCodeAt(i) }
  write(0, 'RIFF')
  view.setUint32(4, 36 + dataBytes, true)
  write(8, 'WAVE')
  write(12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true) // PCM
  view.setUint16(22, 1, true) // mono
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  write(36, 'data')
  view.setUint32(40, dataBytes, true)
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]!))
    view.setInt16(44 + i * 2, clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767), true)
  }
  return out
}

export function computeWaveformPeaks(samples: Float32Array, bins = WAVEFORM_BINS): number[] {
  const n = samples.length
  if (n === 0) return Array.from({ length: bins }, () => 0)
  const peaks: number[] = new Array(bins)
  for (let i = 0; i < bins; i++) {
    const lo = Math.floor((i * n) / bins)
    const hi = Math.max(lo + 1, Math.floor(((i + 1) * n) / bins))
    let max = 0
    for (let j = lo; j < hi && j < n; j++) {
      const a = Math.abs(samples[j]!)
      if (a > max) max = a
    }
    peaks[i] = Math.round(Math.min(1, max) * 10000) / 10000
  }
  return peaks
}

export function measureDecodedWav(decoded: DecodedWav): SoundAcousticMetrics {
  const { samples, sampleRate, channels } = decoded
  const n = samples.length
  const seconds = sampleRate > 0 ? n / sampleRate : 0
  if (n === 0) {
    return {
      seconds: 0, sampleRate, channels, peakDbfs: -96, rmsDbfs: -96, lufs: -96,
      leadingSilenceMs: 0, trailingSilenceMs: 0, clippedSamples: 0, peaks: computeWaveformPeaks(samples),
    }
  }
  let peak = 0
  let sumSq = 0
  let clippedSamples = 0
  let firstActive = -1
  let lastActive = -1
  const silenceThresh = Math.pow(10, -45 / 20)
  for (let i = 0; i < n; i++) {
    const v = samples[i]!
    const a = Math.abs(v)
    if (a > peak) peak = a
    sumSq += v * v
    if (a >= 0.995) clippedSamples++
    if (a > silenceThresh) {
      if (firstActive < 0) firstActive = i
      lastActive = i
    }
  }
  const rms = Math.sqrt(sumSq / n)
  const peakDbfs = Math.round(20 * Math.log10(Math.max(peak, 1e-5)) * 100) / 100
  const rmsDbfs = Math.round(20 * Math.log10(Math.max(rms, 1e-5)) * 100) / 100
  const leadingSilenceMs = firstActive < 0 ? Math.round(seconds * 1000) : Math.round((firstActive / sampleRate) * 1000)
  const trailingSilenceMs = firstActive < 0 ? 0 : Math.round(((n - 1 - lastActive) / sampleRate) * 1000)
  return {
    seconds: Math.round(seconds * 1000) / 1000,
    sampleRate,
    channels,
    peakDbfs,
    rmsDbfs,
    lufs: Math.round((rmsDbfs - 0.7) * 100) / 100,
    leadingSilenceMs,
    trailingSilenceMs,
    clippedSamples,
    peaks: computeWaveformPeaks(samples),
  }
}

export function measureWavBytes(bytes: Uint8Array): SoundAcousticMetrics | null {
  const decoded = decodeWav(bytes)
  return decoded ? measureDecodedWav(decoded) : null
}
