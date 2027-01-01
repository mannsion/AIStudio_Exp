import { Download } from 'lucide-react'
import { memo } from 'react'
import { STAGE_LABELS, type Character, type LiveState, type Run } from '../../contracts/types'
import { formatParam, lookOf } from '../../domain/view'
import { fileUrl } from '../api'
import { MeshView } from './mesh-view'
import { useOpenPictures } from './pictures'

const size = (bytes: number) => bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} kB`

/** The files the motion model and its rig step made, as the run kept them (domain/files.ts roles `engine-…`). */
const isEngineFile = (role: string) => role.startsWith('engine-') || role.startsWith('proto-')

/**
 * The motion stage: the rigged character in the 3D view with the clip this run added chosen and playing (mesh-view.tsx), under it the
 * filmstrip the op drew from the file's own data (eight frames of the clip from the front above the same from the side, the hair
 * included), and the files the motion model wrote, which are kept as they came.
 */
export const MotionView = memo(function MotionView({ character, run, live }: { character: Character; run: Run | null; live: LiveState | null }) {
  const open = useOpenPictures()
  const look = lookOf(run)
  const engine = run?.files.filter((file) => isEngineFile(file.role)) ?? []
  const film = run?.files.find((file) => file.role === 'motion-h3-clip') ?? null
  const reference = run?.files.find((file) => file.role === 'motion-reference' && file.kind === 'image') ?? null
  const mocapLabel = run?.params.mocap === 'flowhmr' ? 'FlowHMR' : 'GEM-X (body + fingers)'
  const asked = run ? (typeof run.params.video === 'string' && run.params.video ? `Followed the video ${run.params.video} with ${mocapLabel}` : typeof run.params.words === 'string' && run.params.words
    ? `${run.params.from === 'video-model' ? `Filmed by MiniMax H3 and read by ${mocapLabel}, from` : `Made by Kimodo${run.params.physicsPolish === true ? ' + ProtoMotions 3 physics polish' : ''} from`} the words “${run.params.words}”, ${formatParam(run.params.seconds)} s${run.params.loop === true ? `, one cycle ${run.params.inPlace === false ? 'travelling' : 'in place'}` : ''}` : null) : null
  const lookButton = look && run
    ? <button type="button" onClick={() => open([{ src: fileUrl({ characterId: character.id, stage: run.stage, runId: run.id, path: look.path }), title: `${STAGE_LABELS[run.stage]}: the clip in eight frames` }])}
      title="Eight frames of the clip, front above and side below. Open large" className="block w-full overflow-hidden rounded border border-border bg-card hover:border-primary">
      <img src={fileUrl({ characterId: character.id, stage: run.stage, runId: run.id, path: look.path })} alt="Eight frames of the clip from the front and from the side" draggable={false}
        className="mx-auto max-h-44 w-full object-contain" />
    </button>
    : null
  return <div className="flex h-full min-h-0 flex-col">
    <div className="min-h-0 flex-1"><MeshView character={character} stage="motion" run={run} live={live} showLook={false} /></div>
    {lookButton || engine.length || asked || film
      ? <div className="shrink-0 space-y-1 border-t border-border bg-muted/20 px-2 py-1.5">
        {asked ? <p className="truncate text-[11px] text-muted-foreground" title={asked}>{asked}</p> : null}
        {film && run
          ? <div className="flex items-start gap-2">
            <figure className="shrink-0">
              <video src={fileUrl({ characterId: character.id, stage: run.stage, runId: run.id, path: film.path })} controls loop muted playsInline preload="metadata"
                poster={reference ? fileUrl({ characterId: character.id, stage: run.stage, runId: run.id, path: reference.path }) : undefined} className="h-44 rounded border border-border bg-black" />
              <figcaption className="mt-0.5 text-[10px] text-muted-foreground">The film the video model made, which {mocapLabel} read. She is drawn without hair in it so the motion reader sees her face (the hair is simulated afterwards)</figcaption>
            </figure>
            <div className="min-w-0 flex-1">{lookButton}</div>
          </div>
          : lookButton}
        {engine.length && run
          ? <ul aria-label="The motion model's files" className="flex flex-wrap gap-x-3 gap-y-0.5 text-[10px] text-muted-foreground">
            {engine.map((file) => <li key={file.path}>
              <a href={fileUrl({ characterId: character.id, stage: run.stage, runId: run.id, path: file.path })} download className="inline-flex items-center gap-1 hover:text-foreground hover:underline" title={file.label}>
                <Download className="size-3" />{file.path} <span className="tabular-nums">{size(file.bytes)}</span>
              </a>
            </li>)}
          </ul>
          : null}
      </div>
      : null}
  </div>
})
