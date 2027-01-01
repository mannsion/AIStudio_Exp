import { applying } from '../query-scope'
import type { ImageJob } from './types'

/** An owner's run query takes each of its `image.run` events as its data (the query reads only that owner's runs). */
export const applyImageRun = applying<ImageJob | null>((_data, event) => event.topic === 'image.run' ? event.payload : undefined)
