import type { Toolset } from '~/server/agents/toolsets/types'
import { TOOLSETS } from '../../contracts/targets'
import { registerMedia } from './media-tools'
import { registerPictures } from './picture-tools'
import { registerTakes } from './take-tools'
import { scratchService } from './handles'
import { BRACES, pinTurnVideo, promptWritten, registerScratch, releaseTurnVideo } from './tools'
import { registerWriter, scriptWorked, writerSubagents } from './writer'
import { scriptPending } from '../../domain/script'
import { generationGuide } from '~/lib/image-inference/instructions'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import { openingOf } from '../../domain/rows'

/**
 * A string's picture engine for Bit's instructions (agent doc toolsets/video-scratch › Pictures): the shared engine guide of the
 * session's picture setup (engine, model, prompt style, its rules, quality and negative words and example, the LoRAs with their
 * trigger words, the size a picture comes out at), or why the setup cannot draw. It changes only when /config does.
 */
async function picturesGuide(context: ToolsetContext, sessionId: string, opening: 'picture' | 'words'): Promise<string> {
  const setup = await scratchService(context.services).pictureSetup(sessionId).catch((error: unknown) => ({ inference: null, size: null, problem: error instanceof Error ? error.message : String(error) }))
  const guide = setup.inference && !setup.problem ? generationGuide(setup.inference, context.docs, setup.size) : ''
  return context.docs.render('toolsets/video-scratch', 'Pictures', {
    ...BRACES, guide, problem: setup.problem, opening_words: opening === 'words',
    size: setup.size ? `${setup.size.width}×${setup.size.height}` : null,
  })
}

/**
 * Bit's one toolset on Scratch (agent docs toolsets/video-scratch; the catalog decides which tools it offers): the string's
 * rows and their words, the first picture, what each row is made from (frames or references), the takes and the stitch, and
 * his script writer (a subagent, agent doc toolsets/video-writer) with the script it lays out.
 */
/** H3Test: whether a request asks for a change to a prompt (not a question about it): "[Video 2] fix it" does, "why does she stutter?" does not. */
export function asksForChange(request: string): boolean {
  const text = request.replace(/^\s*\[Video \d+\]\s*/i, '').trim()
  if (!text || /\?\s*$/.test(text)) return false
  return !/^(what|why|how|is|are|was|were|does|do|did|can|could|should|would|which|when|where|who|explain|tell me|show me)\b/i.test(text)
}

export const videoScratchToolset: Toolset = {
  id: TOOLSETS.scratch,
  register: (context) => { registerScratch(context); registerPictures(context); registerMedia(context); registerTakes(context); registerWriter(context) },
  instructions: async (context) => {
    // H3Test: one video, one prompt; the string's instructions would speak of rows (no backend, as in tests: a string)
    let test = false
    let opening: 'picture' | 'words' | null = null
    try {
      const view = await scratchService(context.services).view(context.subject.id)
      test = view?.session.kind === 'test'
      opening = view && !test ? openingOf(view.session) : null
      // the turn starts: it works on the video active now until it ends, whatever the user opens meanwhile
      // (a real turn has a message; the context meter and /inspect render without one and pin nothing)
      if (view && test && context.messageId) pinTurnVideo(view.session, context.request, context.messageId)
    } catch { test = false }
    // H3Test: how Bit works there, then what he knows about MiniMax H3
    if (test) return `${context.docs.render('toolsets/video-scratch', 'H3Test', BRACES)}\n\n${context.docs.render('toolsets/video-scratch', 'H3 guide', BRACES)}`
    // a string: how Bit works, then the picture engine its scenes open on (no session, as in tests: the instructions alone)
    const instructions = context.docs.render('toolsets/video-scratch', 'Instructions', BRACES)
    return opening ? `${instructions}\n\n${await picturesGuide(context, context.subject.id, opening)}` : instructions
  },
  subagents: writerSubagents,
  // H3Test: a request for a change does not end until the prompt is written (Bit once said "rewritten clean" over an unchanged box);
  // a string: a turn that worked on the script (or asked for one) does not end until every planned row is written and laid out
  pending: async (context) => {
    if (!context.messageId) return null
    const test = promptWritten.has(context.messageId) || !asksForChange(context.request) ? null : 'The user asked for a change and no prompt has changed this turn. Make it now: write_section, set_line or remove_line for a part, write_prompt for a whole new prompt. Do not reply before the box holds the change.'
    const view = await scratchService(context.services).view(context.subject.id).catch(() => null)
    if (!view) return null
    if (view.session.kind === 'test') return test
    return scriptPending(view.session.script, scriptWorked.has(context.messageId) || /\b(?:script|story)\b/i.test(context.request))
  },
  finish: async (context) => { releaseTurnVideo(context.subject.id); promptWritten.delete(context.messageId); scriptWorked.delete(context.messageId) },
}

export const videoToolsets: Toolset[] = [videoScratchToolset]
