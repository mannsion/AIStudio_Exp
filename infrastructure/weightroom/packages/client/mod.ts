export { createClient } from './src/client.ts'
export type { ClientOptions, JobActionKind, WeightroomClient } from './src/client.ts'
export { WeightroomError, isWeightroomError } from './src/errors.ts'
export { createUrlHelpers } from './src/urls.ts'
export { readSseBody, subscribeToEvents } from './src/sse.ts'
export type { EventsOptions } from './src/sse.ts'
export { toSearchParams } from './src/http.ts'
export type { FetchLike, Query, QueryValue } from './src/http.ts'

// Re-export the contract and core types client code is built from, so a host never
// needs to import across the submodule boundary into server/core directly.
export * from '../server/src/contract.ts'
export type {
  CivitaiModelInfo, CivitaiPeriod, CivitaiSearchHit, CivitaiSearchQuery, CivitaiSort, Classification, Claim, ClaimAttribute, Creator, Family,
  FileVariant, Fit, ForgeParent, MergeParent, FitLevel, Format, HfModelInfo, HfRelation, HfSearchHit, HfSearchQuery, HfSort, Job, JobProgress, JobStage, JobState,
  JobType, Kind, KindInfo, License, LoraVariant, MediaItem, Modality, ModelSummary, ModelVersion, Precision, RecordFile, Reference, RegisterInput, RegisterMedia,
  RemoteFile, RemoteImage, Resolution, SearchHit, SearchQuery, SourceId, SourceRef, SourceVocabulary, Stats, Target, TargetRule,
  ViewLink, VocabularyEntry,
} from '../core/src/types.ts'

export type { AssistantBounds } from '../core/src/ports.ts'

// A host's configuration of weightroom (families/kinds/formats/nsfw it supports — re-exported
// above via contract.ts as `WeightroomConfiguration`) and the scope it puts on every endpoint.
export type { Scope } from '../core/src/configuration.ts'
export { configuredFamilies, scopeOf, validateConfiguration } from '../core/src/configuration.ts'
export type { ConfigurationFamily, ConfigurationRule } from '../core/src/configuration.ts'

// Checking a resolved version (or any kind/family/format item) against a target, the same way
// `/api/resolve`'s `fits` and `/api/targets/:id/plan` do.
export { fitFor, fitsFor, planFor } from '../core/src/targets.ts'
