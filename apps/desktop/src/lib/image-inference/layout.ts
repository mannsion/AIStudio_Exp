import type { LayoutFormat } from '../engines/types'
import { promptTokens } from './prompt'

/**
 * Layout boxes: where each thing goes in a picture, for engines that read them in their prompt (an engine's `layout` in
 * app/catalog). Pure: the planners (plan.ts, src/server/picture-jobs/plan.ts) compose a caption and its elements into the exact
 * prompt the engine was trained on.
 *
 * A box is `[top, left, bottom, right]` on a 0–1000 grid per axis, measured from the picture's top-left corner (FLUX 3 Image's
 * own form): the grid stretches with the frame, so on a 2:3 picture a square needs 150 x-units for every 100 y-units.
 *
 * The caption describes the whole picture and cites each element where it belongs as `{{0}}`, `{{1}}`… (the element's index
 * in the list). Composition replaces each citation with what the format reads there: `<person_1>` for flux3 (ids are the
 * element's lowercase class noun and an index, numbered left to right, then top to bottom), nothing for moss and vgl (their
 * elements carry their own captions).
 *
 * Formats:
 * - `flux3`: `<caption> [{"id":"person_1","bbox":[t,l,b,r],"desc":"…"}, …]`. In an edit, a row also says where the element
 *   comes from: `{"id","from","src_bbox","tgt_bbox","desc"}` with `from` `"target"` for a new element (src_bbox null) or
 *   `"ref_image_N"` for one taken from a picture (0 is the picture edited); a null `tgt_bbox` removes it.
 * - `moss`: `{"summary":{"caption":<caption>},"items":[{"label":"character"|"object"|"text","caption":<desc>,"bbox":[y0,x0,y1,x1]
 *   (,"text")}],"bbox_coord_space":"abs_centralized","bbox_format":"yxyx"}` (no spaces), boxes in pixels from the canvas centre:
 *   y0 = floor(top·H/1000) − ⌊H/2⌋, x0 = floor(left·W/1000) − ⌊W/2⌋, y1 = ceil(bottom·H/1000) − ⌊H/2⌋, x1 = ceil(right·W/1000) − ⌊W/2⌋
 *   (exactly ComfyUI's MOSSImageLayoutPrompt).
 * - `vgl`: Bria's structured prompt (FIBO 2.0): `{"short_description":<caption>,"objects":[{"description":<desc>,"location":…,
 *   "relative_size":…,"orientation"?,"pose"?}],…}`; each box becomes location words (a 3×3 grid: "top-left" … "center" …
 *   "bottom-right") and a relative size ("small", "medium", "large within frame") by its area.
 */
export type GridBox = [top: number, left: number, bottom: number, right: number]

/** One element to place. */
export type LayoutElement = {
  /** A lowercase class noun the id is made from (`person`, `head`, `arm`, `background`): letters only. */
  noun: string
  /** Where it goes; null removes it (edit rows only). */
  box: GridBox | null
  /** What it is and looks like (never where it is): opens with its identity. */
  desc: string
  /** moss: a person or creature (`character`), a thing (`object`, the default) or written words (`text`, with `text`). */
  label?: 'character' | 'object' | 'text'
  text?: string
  /** vgl: how it is turned and posed, in words. */
  orientation?: string
  pose?: string
  /** Edit rows: the picture it is taken from (0 the picture edited, 1… the references) and where it is there; absent: a new element. */
  from?: { picture: number; box: GridBox | null }
}

/** A pixel rectangle on a picture of `size`, as a grid box (rounded outward, kept inside 0–1000). */
export function gridBox(rect: { x: number; y: number; width: number; height: number }, size: { width: number; height: number }): GridBox {
  const clamp = (value: number) => Math.min(1000, Math.max(0, value))
  return [
    clamp(Math.floor(round9(rect.y * 1000 / size.height))),
    clamp(Math.floor(round9(rect.x * 1000 / size.width))),
    clamp(Math.ceil(round9((rect.y + rect.height) * 1000 / size.height))),
    clamp(Math.ceil(round9((rect.x + rect.width) * 1000 / size.width))),
  ]
}

/** Rounds to 9 decimals, so a float's noise never moves a floor or a ceiling. */
const round9 = (value: number) => Math.round(value * 1e9) / 1e9

/** Each element's id as the flux3 format writes it (`person_1`): one numbering for the caption and the rows. */
export function layoutIds(elements: readonly LayoutElement[]): string[] {
  const place = (element: LayoutElement) => element.box ?? element.from?.box ?? null
  const ids: string[] = new Array(elements.length)
  const nouns = new Set(elements.map((element) => element.noun))
  for (const noun of nouns) {
    const same = elements.map((element, index) => ({ element, index })).filter((entry) => entry.element.noun === noun)
    same.sort((a, b) => {
      const boxA = place(a.element)
      const boxB = place(b.element)
      if (boxA && boxB) return boxA[1] - boxB[1] || boxA[0] - boxB[0] || a.index - b.index
      return boxA ? -1 : boxB ? 1 : a.index - b.index
    })
    same.forEach((entry, order) => { ids[entry.index] = `${noun}_${order + 1}` })
  }
  return ids
}

const CITATION = /\{\{(\d+)\}\}/g

/** The caption with its citations removed and the spaces they leave collapsed. */
function plainCaption(caption: string): string {
  return caption.replace(CITATION, '').replace(/ {2,}/g, ' ').trim()
}

/**
 * The prompt an engine reads: the caption with its citations resolved, and the elements in the format's own form. `size` is
 * the picture's (moss boxes are pixels); `edit` writes edit rows (flux3) for an edit.
 */
export function composeLayout(format: LayoutFormat, caption: string, elements: readonly LayoutElement[], size: { width: number; height: number }, edit: boolean): string {
  if (format === 'flux3') {
    const ids = layoutIds(elements)
    const text = caption.replace(CITATION, (match, index) => ids[Number(index)] ? `<${ids[Number(index)]}>` : match)
    const rows = elements.map((element, index) => edit
      ? { id: ids[index], from: element.from ? `ref_image_${element.from.picture}` : 'target', src_bbox: element.from?.box ?? null, tgt_bbox: element.box, desc: element.desc }
      : { id: ids[index], bbox: element.box, desc: element.desc })
    return `${text} ${JSON.stringify(rows)}`
  }
  const placed = elements.filter((element): element is LayoutElement & { box: GridBox } => element.box !== null)
  if (format === 'moss') {
    const { width, height } = size
    const items = placed.map((element) => {
      const [top, left, bottom, right] = element.box
      // the node's own key order: label, caption, text (text items), bbox
      return {
        label: element.label ?? 'object', caption: element.desc,
        ...(element.label === 'text' ? { text: element.text ?? '' } : {}),
        bbox: [
          Math.floor(round9(top * height / 1000)) - Math.floor(height / 2),
          Math.floor(round9(left * width / 1000)) - Math.floor(width / 2),
          Math.ceil(round9(bottom * height / 1000)) - Math.floor(height / 2),
          Math.ceil(round9(right * width / 1000)) - Math.floor(width / 2),
        ],
      }
    })
    return JSON.stringify({ summary: { caption: plainCaption(caption) }, items, bbox_coord_space: 'abs_centralized', bbox_format: 'yxyx' })
  }
  const objects = placed.map((element) => {
    const [top, left, bottom, right] = element.box
    const third = (value: number, names: [string, string, string]) => value < 1000 / 3 ? names[0] : value < 2000 / 3 ? names[1] : names[2]
    const row = third((top + bottom) / 2, ['top', 'center', 'bottom'])
    const column = third((left + right) / 2, ['left', 'center', 'right'])
    const share = (bottom - top) * (right - left) / 1e6
    return {
      description: element.desc, location: row === 'center' && column === 'center' ? 'center' : `${row}-${column}`,
      relative_size: share < 0.1 ? 'small' : share < 0.35 ? 'medium' : 'large within frame',
      ...(element.orientation ? { orientation: element.orientation } : {}), ...(element.pose ? { pose: element.pose } : {}),
    }
  })
  // an edit's structured prompt is the same caption with the change it asks for (Bria's `edit_instruction`; at most 5 objects)
  return JSON.stringify({
    short_description: plainCaption(caption), objects, background_setting: '', lighting: {}, aesthetics: {}, photographic_characteristics: {},
    style_medium: '', context: '', artistic_style: '', ...(edit ? { edit_instruction: plainCaption(caption) } : {}),
  })
}

/** Whether a value is a box on the 0–1000 grid with top before bottom and left before right. */
function boxFits(box: GridBox): boolean {
  return box.length === 4 && box.every((value) => Number.isFinite(value) && value >= 0 && value <= 1000) && box[0] < box[2] && box[1] < box[3]
}

/**
 * What is wrong with a layout, in one sentence, or null: no elements, more than `maxBoxes`, a noun that is not lowercase
 * letters, an empty desc, a box outside 0–1000 or with top ≥ bottom or left ≥ right, a citation of an element that does not
 * exist, an element the caption never cites (flux3), a removed or moved element in a format or call that takes no edit rows.
 */
export function layoutProblem(format: LayoutFormat, caption: string, elements: readonly LayoutElement[], options: { edit: boolean; maxBoxes: number }): string | null {
  if (!elements.length) return 'A layout needs at least one element.'
  if (elements.length > options.maxBoxes) return `A layout takes at most ${options.maxBoxes} boxes; ${elements.length} were given.`
  if (options.edit && format === 'moss') return 'This engine\'s layout takes no edit rows.'
  const boxRule = 'a box is [top, left, bottom, right] inside 0–1000, with top before bottom and left before right'
  for (const [index, element] of elements.entries()) {
    const name = `Element ${index} (${element.noun})`
    if (!/^[a-z]+$/.test(element.noun)) return `Element ${index} has the noun "${element.noun}"; a noun is lowercase letters only, like person or background.`
    if (!element.desc.trim()) return `${name} has no description.`
    if (element.box && !boxFits(element.box)) return `${name} has a box that does not fit: ${boxRule}.`
    if (element.from?.box && !boxFits(element.from.box)) return `${name} has a source box that does not fit: ${boxRule}.`
    if (!options.edit && (element.box === null || element.from)) return `${name} is removed or moved, which only an edit can do.`
    if (options.edit && element.box === null && !element.from) return `${name} is removed but says no picture it comes from.`
  }
  const cited = new Set<number>()
  for (const match of caption.matchAll(CITATION)) {
    const index = Number(match[1])
    if (index >= elements.length) return `The caption cites {{${index}}}, but there is no element ${index}.`
    cited.add(index)
  }
  if (format === 'flux3') {
    for (const [index, element] of elements.entries()) {
      if (element.box !== null && !cited.has(index)) return `Element ${index} (${element.noun}) is never cited in the caption; write {{${index}}} where it belongs.`
    }
  }
  return null
}

/**
 * A cautious count of the prompt tokens a composed layout prompt costs: its words at the app's usual estimate (prompt.ts) and
 * every digit and JSON mark as a token of its own (Qwen tokenizers split them so), so the engine's cap is never passed.
 */
export function layoutTokens(prompt: string): number {
  const marks = prompt.match(/[0-9{}\[\]":,]/g)?.length ?? 0
  return promptTokens(prompt.replace(/[0-9{}\[\]":,]/g, '')) + marks
}
