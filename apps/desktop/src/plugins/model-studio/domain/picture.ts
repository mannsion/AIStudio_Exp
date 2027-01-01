import * as v from 'valibot'
import { defaultStoredPicture } from '~/lib/pictures/carry'
import type { PictureMetadata, PictureRef, StoredPicture } from '~/lib/pictures/types'
import type { ForgeRender } from '../contracts/types'
import { forgeIdSchema } from '../contracts/validation'

/**
 * A render's picture as the picture system names it (src/lib/pictures/types.ts): source `forge-render`, ref
 * `<session id>/<render id>`. Masks and traces are files of a render, not pictures. Pure; shared by the server adapter and
 * the client.
 */
export const FORGE_RENDER_SOURCE = 'forge-render'

export const forgePictureRef = (sessionId: string, renderId: string): PictureRef => ({ source: FORGE_RENDER_SOURCE, ref: `${sessionId}/${renderId}` })

export function parseForgePictureRef(ref: PictureRef): { sessionId: string; renderId: string } | null {
  if (ref.source !== FORGE_RENDER_SOURCE) return null
  const [sessionId, renderId, ...rest] = ref.ref.split('/')
  return !rest.length && v.is(forgeIdSchema, sessionId) && v.is(forgeIdSchema, renderId) ? { sessionId: sessionId!, renderId: renderId! } : null
}

/** A render made before pictures carried metadata reads as generated, nothing known beyond that. */
export const forgeStoredPicture = (render: ForgeRender): StoredPicture => render.picture ?? defaultStoredPicture('generated')

const number = (value: unknown) => typeof value === 'number' && Number.isFinite(value) ? value : null

/** Everything about a finished render's picture: its record read now, the stored block merged in. */
export function forgePictureMetadata(render: ForgeRender, file: { width: number; height: number; bytes: number }): PictureMetadata {
  const { recipe } = render
  return {
    ...forgeStoredPicture(render),
    schema: 'aistudio.picture/1', ref: forgePictureRef(render.session, render.id), label: render.label,
    width: file.width, height: file.height, bytes: file.bytes, contentType: 'image/png',
    createdAt: render.finishedAt ?? render.createdAt,
    made: {
      operation: 'render', workflow: render.workflow, prompt: recipe.prompt || null, negative: recipe.negative || null,
      model: recipe.setup.model || (typeof render.parameters.model === 'string' && render.parameters.model ? render.parameters.model : null) || (typeof render.parameters.model_gguf === 'string' && render.parameters.model_gguf ? render.parameters.model_gguf : null) || null,
      loras: recipe.rack.filter((lora) => !lora.muted).map((lora) => ({ name: lora.name, strength: lora.strength })),
      seed: recipe.seed, steps: recipe.setup.steps ?? number(render.parameters.steps), references: [],
    },
  }
}
