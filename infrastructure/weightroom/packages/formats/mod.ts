/**
 * Pure, browser-safe readers over a byte-range source. Bun/Node file I/O lives in `./file.ts`
 * (`@weightroom/formats/file`) instead — never imported from here.
 */

export { readSafetensorsHeader, type SafetensorsHeader } from './src/safetensors.ts'
export {
  applyScale, bf16Bytes, convrotRotate, FLOAT_DTYPES, FP8_DTYPES, type FloatDtype, type Fp8Dtype, floatsOf, isConvrotGroupSize, quantizeConvrot, quantizeRowsInt8, safetensorsHeader, type SafetensorsEntry, type SourceDtype,
} from './src/convrot.ts'
export { type GgufArraySummary, type GgufMetadata, readGgufMetadata } from './src/gguf.ts'
export { inspect } from './src/inspect.ts'
export { byteSourceReader } from './src/byte-source.ts'
export {
  claimsFromGgufArchitecture,
  claimsFromSafetensorsMetadata,
  claimsFromTensorSignatures,
  GGML_TENSOR_TYPE_LABEL,
  GGUF_FILE_TYPE_LABEL,
  normalizeSafetensorsDtype,
  normalizeTensorName,
  type TensorEntry,
  TensorIndex,
} from './src/signatures.ts'
