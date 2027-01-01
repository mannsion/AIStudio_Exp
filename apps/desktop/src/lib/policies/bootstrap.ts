import * as v from 'valibot'
import source from '../../../../../infrastructure/configuration/bootstrap/desktop.json' with { type: 'json' }

const positiveInteger = v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(Number.MAX_SAFE_INTEGER))
const schema = v.strictObject({
  $schema: v.literal('aistudio.desktop-bootstrap/v1'), version: v.literal(1),
  query: v.strictObject({ staleMs: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(Number.MAX_SAFE_INTEGER)), refetchOnWindowFocus: v.boolean() }),
  storage: v.strictObject({ documentReadBytes: positiveInteger, binaryReadBytes: positiveInteger }),
  settings: v.strictObject({ documentBytes: positiveInteger, documents: positiveInteger, totalBytes: positiveInteger, metadataBytes: positiveInteger, broadcastBytes: positiveInteger, readAttempts: positiveInteger, idChars: positiveInteger }),
  secrets: v.strictObject({ bytes: positiveInteger, entries: positiveInteger, valueChars: positiveInteger, idChars: positiveInteger }),
  state: v.strictObject({ documentBytes: positiveInteger, rememberedBytes: positiveInteger, workspaceMemoryBytes: positiveInteger }),
})

/** Transport and envelope limits are required before storage can supply runtime app policies. */
const desktop = v.parse(schema, source)
export const desktopBootstrap = desktop
