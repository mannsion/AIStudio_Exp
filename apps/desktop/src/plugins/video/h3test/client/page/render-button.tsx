import { Loader2, Play } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import { Button } from '~/components/ui/button'
import { scratchCalls } from '~/plugins/video/scratch/client/calls'
import { rowOf, useScratchActions, useScratchSelect } from '~/plugins/video/scratch/client/state/scratch-context'
import type { H3RecipeId } from '~/plugins/video/scratch/contracts/types'
import { recipeOf, recipeVideo } from '~/plugins/video/scratch/domain/recipes'
import { flushPrompt } from './prompt-editor'

/** The sound pass in words. */
const SOUND = { off: 'no sound pass', on: 'sound pass', auto: 'sound pass when a LoRA needs it' } as const

/**
 * Render: one video of the shot with the recipe, model and LoRAs beside it (what else it will be, its length, canvas, steps and
 * sound pass, is in its tooltip). Ctrl/Cmd+Enter presses it from anywhere on the page.
 */
export function RenderButton({ rowId, recipe }: { rowId: string; recipe: H3RecipeId }) {
  const meta = recipeOf(recipe)
  const choice = useScratchSelect((data) => data.session.recipes?.[recipe])
  const video = useScratchSelect((data) => data.session.video)
  const seconds = useScratchSelect((data) => rowOf(data, rowId)?.seconds ?? video.seconds)
  const { sessionId, run, notify } = useScratchActions()
  const [sending, setSending] = useState(false)
  // the canvas and the sound pass as this render runs them (the top bar's switch can turn the sound pass off)
  const { size, sound } = recipeVideo(video, meta, choice, [])
  const details = [`${seconds} s`, `${size.width}×${size.height}`, `${meta.steps} steps`, SOUND[sound?.pass ?? meta.sound.pass]].join(' · ')

  const render = useCallback(async () => {
    if (sending) return
    setSending(true)
    try {
      await flushPrompt(rowId)
      const made = await run(() => scratchCalls.renderRow(sessionId, rowId, { recipe }))
      if (made?.length) notify(`${meta.label}: rendering`)
    } finally {
      setSending(false)
    }
  }, [sending, rowId, run, sessionId, recipe, notify, meta.label])

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => { if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') { event.preventDefault(); void render() } }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [render])

  return <Button onClick={() => void render()} disabled={sending} title={`Render one video with ${meta.label}: ${details} (Ctrl+Enter)`} className="h-8 shrink-0 rounded-none px-4 text-sm font-semibold shadow-none">
    {sending ? <Loader2 className="size-4 animate-spin" /> : <Play className="size-4 fill-current" />}Render
  </Button>
}
