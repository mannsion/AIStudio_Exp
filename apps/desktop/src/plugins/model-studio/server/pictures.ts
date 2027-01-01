import * as v from 'valibot'
import { registerPictureAdapter, type PictureAdapter } from '~/server/pictures'
import { pngSize } from '~/server/image-runs/png'
import type { AppPolicies } from '~/lib/policies/schema'
import { readPolicies } from '~/server/policies/store'
import type { FileStore } from '~/server/storage/file-store'
import { renderImage, STUDIO_LORA } from '../contracts/storage'
import { forgeIdSchema } from '../contracts/validation'
import { FORGE_RENDER_SOURCE, forgePictureMetadata, parseForgePictureRef } from '../domain/picture'
import { createForgeStore } from './session-store'

/** `studio/lora/sessions/<session>/renders/<render>/image.png`: a render's picture (masks sit beside it and are not pictures). */
const IMAGE_PATH = new RegExp(`^${STUDIO_LORA}/sessions/([^/]+)/renders/([^/]+)/image\\.png$`)

/**
 * The `forge-render` source of the picture system: one picture per finished render, read from its render.json and written
 * back through the forge store's own queue. `policies` is how the store reads the workspace's limits (tests give their own).
 */
export function createForgePictureAdapter(policies: () => Promise<AppPolicies> = readPolicies): PictureAdapter {
  const forge = (store: FileStore) => createForgeStore(store, policies)
  return {
    source: FORGE_RENDER_SOURCE, plugin: 'model-studio', prefixes: [`${STUDIO_LORA}/sessions/`],
    refOf(path) {
      const match = IMAGE_PATH.exec(path)
      return match && v.is(forgeIdSchema, match[1]) && v.is(forgeIdSchema, match[2]) ? { source: FORGE_RENDER_SOURCE, ref: `${match[1]}/${match[2]}` } : null
    },
    pathOf(ref) {
      const id = parseForgePictureRef(ref)
      return id && renderImage(id.sessionId, id.renderId)
    },
    async metadata(store, ref) {
      const id = parseForgePictureRef(ref)
      if (!id) return null
      const studio = forge(store)
      const render = await studio.render(id.sessionId, id.renderId).catch(() => null)
      if (render?.status !== 'complete') return null
      const png = await studio.readImage(id.sessionId, id.renderId).catch(() => null)
      return png ? forgePictureMetadata(render, { ...pngSize(png), bytes: png.byteLength }) : null
    },
    async update(store, ref, patch) {
      const id = parseForgePictureRef(ref)
      return id ? forge(store).setRenderPicture(id.sessionId, id.renderId, patch).catch(() => false) : false
    },
  }
}

export const forgePictureAdapter = createForgePictureAdapter()

/** Registers the adapter (the plugin's server module does, when it loads). */
export const registerForgePictures = () => registerPictureAdapter(forgePictureAdapter)
