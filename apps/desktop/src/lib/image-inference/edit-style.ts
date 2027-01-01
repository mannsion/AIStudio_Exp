/**
 * How an edit engine is told what to make: Qwen-Image 2.1 Edit follows an instruction that names its pictures "image 1", "image 2"…;
 * FLUX 3 Image Klein follows a complete caption of the result that names them <ref_image_0>, <ref_image_1>… (its engine doc's Edit
 * usage: a one-line instruction reframes the shot); Fibo 2.0 follows an instruction (or a JSON caption of the result) that names them
 * <image_1>, <image_2>….
 */
export type EditStyle = 'instruction' | 'caption' | 'tagged'

const CAPTION_EDITS: ReadonlySet<string> = new Set(['flux3-klein'])

const TAGGED_EDITS: ReadonlySet<string> = new Set(['fibo2'])

export const editStyleOf = (engine: string): EditStyle => (CAPTION_EDITS.has(engine) ? 'caption' : TAGGED_EDITS.has(engine) ? 'tagged' : 'instruction')

/** The name of an edit's picture as its engine reads it: 0 is the picture edited, 1… the references in order. */
export const pictureName = (style: EditStyle, index: number): string => (style === 'caption' ? `<ref_image_${index}>` : style === 'tagged' ? `<image_${index + 1}>` : `image ${index + 1}`)
