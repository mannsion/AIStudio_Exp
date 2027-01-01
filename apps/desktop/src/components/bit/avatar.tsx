import { useEffect, useId, useRef, useState, type Ref } from 'react'
import { GEAR, type GearId } from './gear'
import { HATS, type HatId } from './hats'

export type BitState = 'idle' | 'dance' | 'fly' | 'grab' | 'twist' | 'scan' | 'press' | 'paint' | 'work' | 'celebrate' | 'confused' | 'judge' | 'inspect' | 'think' | 'cheer' | 'toss' | 'block'
  | 'clap' | 'shout' | 'stamp' | 'watch' | 'munch' | 'look'

/** What each state looks like, for the avatar's accessible name. */
export const POSE: Record<BitState, string> = {
  idle: 'resting', dance: 'dancing', fly: 'flying', grab: 'grabbing', twist: 'turning a dial', scan: 'scanning', press: 'pressing', paint: 'painting',
  work: 'working', celebrate: 'celebrating', confused: 'puzzled', judge: 'putting on glasses', inspect: 'inspecting a picture', think: 'thinking', cheer: 'cheering', toss: 'tossing something', block: 'holding up both hands',
  clap: 'snapping a clapperboard', shout: 'calling out', stamp: 'bringing down a gavel', watch: 'watching', munch: 'munching popcorn', look: 'looking around',
}

/** Bit's motion, all CSS keyframes on the avatar's parts, keyed by `data-state` (and `data-antenna`, `data-lamp` for the hat,
 * `data-docked` while he rests in his dock: no thought cloud over the toolbar, a calmer hand at work, his lamp and antenna glowing
 * softly like a standby light). Colors are theme tokens. */
const CSS = `
.bit-svg{overflow:visible;display:block}
.bit-svg .bit-bob{animation:bit-bob 2.4s ease-in-out infinite;transform-origin:48px 80px}
.bit-svg .bit-arm{transform-origin:62px 52px}
.bit-svg .bit-head{transform-origin:48px 42px}
.bit-svg .bit-flame,.bit-svg .bit-beam,.bit-svg .bit-qmark,.bit-svg .bit-confetti,.bit-svg .bit-scanlines,.bit-svg .bit-think{opacity:0}
.bit-svg .bit-arm-l{transform-origin:34px 52px}
.bit-svg .bit-eye{transform-origin:center;transform-box:fill-box;animation:bit-blink 5s infinite}
.bit-svg .bit-pupil{transform:translate(calc(var(--bit-gx,0)*1px),calc(var(--bit-gy,0)*1px));transition:transform .18s ease-out}
.bit-svg .bit-body{transform-origin:48px 76px;transform-box:view-box;animation:bit-breathe 3.2s ease-in-out infinite}
.bit-svg .bit-antenna{transform-origin:48px 12px;animation:bit-sway 3.4s ease-in-out infinite;transition:opacity .15s}
.bit-svg[data-antenna=hidden] .bit-antenna{opacity:0;transition-delay:.2s}
.bit-svg .bit-happy,.bit-svg .bit-brow{opacity:0}
.bit-svg[data-state=scan] .bit-eye,.bit-svg[data-state=paint] .bit-eye{animation:none;transform:scaleY(.5)}
.bit-svg[data-state=work] .bit-eye{animation:none;transform:scaleY(.6)}
.bit-svg[data-state=inspect] .bit-eye,.bit-svg[data-state=judge] .bit-eye{animation:none;transform:scaleY(.8)}
.bit-svg[data-state=think] .bit-eye{animation:none}
.bit-svg[data-state=press] .bit-eye{animation:none;transform:scaleY(.7)}
.bit-svg[data-state=celebrate] .bit-eye,.bit-svg[data-state=cheer] .bit-eye{animation:bit-wide .3s ease-out forwards}
.bit-svg[data-state=celebrate] .bit-happy,.bit-svg[data-state=cheer] .bit-happy{animation:bit-appear 0s .3s both}
.bit-svg[data-state=confused] .bit-brow{opacity:1}
.bit-svg[data-state=confused] .bit-eye{animation:none}
.bit-svg[data-state=twist] .bit-antenna,.bit-svg[data-state=work] .bit-antenna,.bit-svg[data-state=fly] .bit-antenna{animation-duration:.45s}
.bit-svg[data-state=press] .bit-arm{animation:bit-press .6s ease-in-out infinite}
.bit-svg[data-state=paint] .bit-arm{animation:bit-paint .32s ease-in-out infinite alternate}
.bit-svg[data-state=work] .bit-arm{animation:bit-hit .38s ease-in infinite}
.bit-svg[data-state=work] .bit-bob{animation:bit-work .38s ease-in-out infinite}
.bit-svg[data-state=confused] .bit-bob{animation:bit-droop 1.6s ease-in-out infinite}
.bit-svg[data-state=dance] .bit-bob{animation:bit-dance .7s ease-in-out infinite}
.bit-svg[data-state=dance] .bit-arm{animation:bit-wave .7s ease-in-out infinite}
.bit-svg[data-state=fly] .bit-bob{animation:bit-fly .5s ease-in-out infinite;transform:rotate(-8deg)}
.bit-svg[data-state=fly] .bit-flame{opacity:1;animation:bit-flame .16s linear infinite;transform-origin:48px 76px}
.bit-svg[data-state=grab] .bit-arm{animation:bit-grab .5s ease-in-out infinite}
.bit-svg[data-state=twist] .bit-arm{animation:bit-twist .45s ease-in-out infinite}
.bit-svg[data-state=scan] .bit-beam{opacity:.5;animation:bit-beam .6s ease-in-out infinite alternate}
.bit-svg[data-state=scan] .bit-head{animation:bit-sweep 1.2s ease-in-out infinite}
.bit-svg[data-state=celebrate] .bit-bob{animation:bit-jump .55s ease-out infinite}
.bit-svg[data-state=celebrate] .bit-confetti{opacity:1;animation:bit-confetti .55s ease-out infinite}
.bit-svg[data-state=celebrate] .bit-arm{animation:bit-wave .3s ease-in-out infinite}
.bit-svg[data-state=confused] .bit-head{animation:bit-shake .6s ease-in-out infinite}
.bit-svg[data-state=confused] .bit-qmark{opacity:1;animation:bit-pop .6s ease-out}
.bit-svg .bit-glasses{animation:bit-glasses-on .95s ease-out both}
.bit-svg[data-state=judge] .bit-arm{animation:bit-bridge .95s ease-in-out both}
.bit-svg[data-state=inspect] .bit-head{animation:bit-sweep 1.4s ease-in-out infinite}
.bit-svg[data-state=think] .bit-arm{transform:rotate(-166deg)}
.bit-svg[data-state=think] .bit-head{animation:bit-tilt 1.8s ease-in-out infinite}
.bit-svg[data-state=think] .bit-think{opacity:1;animation:bit-pop .3s ease-out;transform-box:fill-box;transform-origin:left bottom}
.bit-svg[data-state=think] .bit-dot{animation:bit-dot 1s ease-in-out infinite}
.bit-svg .bit-cog{transform-box:fill-box;transform-origin:center;animation:bit-roll 1.6s linear infinite}
.bit-svg[data-state=cheer] .bit-bob{animation:bit-jump .55s ease-out infinite}
.bit-svg[data-state=cheer] .bit-arm{animation:bit-cheer-r .3s ease-in-out infinite alternate}
.bit-svg[data-state=cheer] .bit-arm-l{animation:bit-cheer-l .3s ease-in-out infinite alternate}
.bit-svg[data-state=toss] .bit-arm{animation:bit-hit .35s ease-in infinite}
.bit-svg[data-state=block] .bit-arm{animation:bit-cheer-r 1.1s ease-in-out infinite alternate}
.bit-svg[data-state=block] .bit-arm-l{animation:bit-cheer-l 1.1s ease-in-out infinite alternate}
.bit-svg[data-state=block] .bit-brow{opacity:1}
.bit-svg[data-state=block] .bit-eye{animation:none}
.bit-svg .bit-hand{transform-origin:0 0}
.bit-svg[data-state=clap] .bit-arm,.bit-svg[data-state=clap] .bit-hand,.bit-svg[data-state=shout] .bit-arm,.bit-svg[data-state=shout] .bit-hand{transition:transform .2s ease-out}
.bit-svg[data-state=clap] .bit-arm{transform:rotate(-58deg)}
.bit-svg[data-state=clap] .bit-hand{transform:rotate(58deg)}
.bit-svg[data-state=clap] .bit-eye{animation:none;transform:scaleY(.75)}
.bit-svg[data-state=shout] .bit-arm{transform:rotate(-24deg)}
.bit-svg[data-state=shout] .bit-hand{transform:rotate(24deg)}
.bit-svg[data-state=shout] .bit-head{animation:bit-shiver .16s linear infinite}
.bit-svg[data-state=shout] .bit-eye{animation:none;transform:scaleY(.55)}
.bit-svg[data-state=stamp] .bit-eye{animation:none;transform:scaleY(.6)}
.bit-svg[data-state=stamp] .bit-brow{opacity:1}
.bit-svg[data-state=watch] .bit-bob,.bit-svg[data-state=munch] .bit-bob{animation:none}
.bit-svg .bit-kernel{opacity:0}
.bit-svg .bit-chew{transform-box:fill-box;transform-origin:center}
.bit-svg[data-state=munch] .bit-arm-l{animation:bit-munch .8s ease-in-out both}
.bit-svg[data-state=munch] .bit-kernel{animation:bit-kernel .8s ease-in-out both}
.bit-svg[data-state=munch] .bit-chew{animation:bit-chew .22s ease-in-out .32s 3}
.bit-svg[data-state=look] .bit-head{animation:bit-look 1.6s ease-in-out infinite}
.bit-svg .bit-lamp-beam,.bit-svg .bit-lamp-glow{opacity:0}
.bit-svg .bit-lamp-beam{transform-origin:48px 9px}
.bit-svg[data-state=work] .bit-lamp-beam,.bit-svg[data-state=scan] .bit-lamp-beam{opacity:.7;animation:bit-lamp 1.3s ease-in-out infinite alternate}
.bit-svg[data-state=work] .bit-lamp-glow,.bit-svg[data-state=scan] .bit-lamp-glow{opacity:.45;animation:bit-glow 1s ease-in-out infinite}
.bit-svg[data-lamp] .bit-beam{display:none}
.bit-svg .bit-dice{animation:bit-roll .8s linear infinite;transform-origin:0 -12px}
.bit-svg .bit-hammer{animation:bit-hit .5s ease-in infinite;transform-origin:0 0}
.bit-svg .bit-smoke{animation:bit-smoke 1.4s ease-out infinite}
.bit-svg .bit-glow{animation:bit-glow 1s ease-in-out infinite}
.bit-svg .bit-liquid{animation:bit-slosh 1s ease-in-out infinite}
.bit-svg .bit-clapstick{transform-origin:-11px -18.4px;transform:rotate(-22deg)}
.bit-svg .bit-reel{transform-origin:0 -14px;animation:bit-roll 2.6s linear infinite}
.bit-svg .bit-snip-a,.bit-svg .bit-snip-b{transform-origin:0 -11px}
.bit-svg .bit-snip-a{animation:bit-snip-a .5s ease-in-out infinite alternate}
.bit-svg .bit-snip-b{animation:bit-snip-b .5s ease-in-out infinite alternate}
.bit-gear-in{animation:bit-draw .22s ease-out both;transform-origin:0 0}
.bit-gear-out{animation:bit-holster .2s ease-in both;transform-origin:0 0}
.bit-hat-on{animation:bit-hat-on .45s ease-out both;transform-origin:48px 14px}
.bit-hat-off{animation:bit-hat-off .32s ease-in both;transform-origin:48px 14px}
.bit-bubble{animation:bit-bubble var(--bit-life,3.2s) ease-out both}
.bit-ring{border:2px solid var(--primary);border-radius:12px}
@keyframes bit-glasses-on{0%{transform:translateY(-16px);opacity:0}35%{transform:translateY(2px);opacity:1}55%{transform:translateY(2.5px)}75%{transform:translateY(-1px)}100%{transform:translateY(0)}}
@keyframes bit-bridge{0%,100%{transform:rotate(0)}30%,60%{transform:rotate(-135deg)}45%{transform:rotate(-128deg)}}
@keyframes bit-tilt{0%,100%{transform:rotate(-6deg)}50%{transform:rotate(-9deg)}}
@keyframes bit-dot{0%,100%{opacity:.25}40%{opacity:1}}
@keyframes bit-cheer-r{from{transform:rotate(-100deg)}to{transform:rotate(-125deg)}}
@keyframes bit-cheer-l{from{transform:rotate(100deg)}to{transform:rotate(125deg)}}
@keyframes bit-bob{50%{transform:translateY(-3px)}}
@keyframes bit-breathe{50%{transform:scale(1.025,1.04)}}
@keyframes bit-sway{25%{transform:rotate(7deg)}75%{transform:rotate(-7deg)}}
@keyframes bit-wide{0%{transform:scale(1)}60%{transform:scale(1.4)}100%{transform:scale(1.4);opacity:0}}
@keyframes bit-appear{from{opacity:0}to{opacity:1}}
@keyframes bit-press{0%,100%{transform:rotate(0)}35%{transform:rotate(-40deg)}55%{transform:rotate(24deg)}}
@keyframes bit-paint{from{transform:rotate(-14deg)}to{transform:rotate(20deg)}}
@keyframes bit-work{50%{transform:translateY(1.5px)}}
@keyframes bit-droop{50%{transform:translateY(2px) rotate(-2deg)}}
@keyframes bit-blink{0%,94%,100%{transform:scaleY(1)}97%{transform:scaleY(.1)}}
@keyframes bit-dance{25%{transform:translateY(-4px) rotate(-6deg)}75%{transform:translateY(-4px) rotate(6deg)}}
@keyframes bit-wave{50%{transform:rotate(-28deg)}}
@keyframes bit-fly{50%{transform:translateY(-3px) rotate(-8deg)}}
@keyframes bit-flame{50%{transform:scaleY(1.5)}}
@keyframes bit-grab{50%{transform:rotate(18deg) scale(1.05)}}
@keyframes bit-twist{25%{transform:rotate(-14deg)}75%{transform:rotate(14deg)}}
@keyframes bit-beam{from{transform:translateX(-6px)}to{transform:translateX(6px)}}
@keyframes bit-sweep{25%{transform:rotate(-5deg)}75%{transform:rotate(5deg)}}
@keyframes bit-jump{40%{transform:translateY(-12px)}}
@keyframes bit-confetti{from{transform:translateY(8px)}to{transform:translateY(-6px);opacity:0}}
@keyframes bit-shake{25%{transform:rotate(-8deg)}75%{transform:rotate(8deg)}}
@keyframes bit-pop{from{transform:scale(.2)}}
@keyframes bit-roll{to{transform:rotate(360deg)}}
@keyframes bit-hit{60%{transform:rotate(-40deg)}100%{transform:rotate(15deg)}}
@keyframes bit-smoke{from{transform:translateY(0);opacity:1}to{transform:translateY(-10px);opacity:0}}
@keyframes bit-glow{50%{opacity:.3}}
@keyframes bit-slosh{50%{transform:translateY(-1.5px)}}
@keyframes bit-draw{from{transform:translate(-8px,10px) rotate(-70deg) scale(.2);opacity:0}}
@keyframes bit-holster{to{transform:translate(-10px,12px) rotate(70deg) scale(.1);opacity:0}}
@keyframes bit-hat-on{0%{transform:translateY(-24px);opacity:0}40%{transform:translateY(1.5px);opacity:1}62%{transform:translateY(-1.5px)}82%{transform:translateY(.5px)}100%{transform:none}}
@keyframes bit-hat-off{0%{transform:none;opacity:1}100%{transform:translate(8px,-26px) rotate(28deg);opacity:0}}
@keyframes bit-lamp{from{transform:rotate(-4deg)}to{transform:rotate(4deg)}}
@keyframes bit-shiver{25%{transform:translateX(-.6px)}75%{transform:translateX(.6px)}}
@keyframes bit-munch{0%,100%{transform:rotate(0)}35%,55%{transform:rotate(155deg)}}
@keyframes bit-kernel{0%,30%{opacity:1}40%,100%{opacity:0}}
@keyframes bit-chew{50%{transform:scaleY(.4)}}
@keyframes bit-look{0%,100%{transform:rotate(0)}30%{transform:rotate(-5deg)}70%{transform:rotate(5deg)}}
@keyframes bit-snip-a{from{transform:rotate(-7deg)}to{transform:rotate(2deg)}}
@keyframes bit-snip-b{from{transform:rotate(7deg)}to{transform:rotate(-2deg)}}
@keyframes bit-bubble{0%{opacity:0;transform:translateY(6px)}8%{opacity:1;transform:none}80%{opacity:1}100%{opacity:0}}
.bit-svg[data-docked] .bit-think{display:none}
.bit-svg[data-docked] .bit-lamp-glow{animation:bit-standby 2.8s ease-in-out infinite}
.bit-svg[data-docked] .bit-antenna circle{animation:bit-standby-tip 2.8s ease-in-out infinite}
.bit-svg[data-docked][data-state=work] .bit-arm{animation:none}
.bit-svg[data-docked][data-state=work] .bit-bob{animation:bit-bob 1.2s ease-in-out infinite}
@keyframes bit-standby{0%,100%{opacity:.12}50%{opacity:.5}}
@keyframes bit-standby-tip{0%,100%{opacity:1}50%{opacity:.5}}
@media (prefers-reduced-motion: reduce){.bit-svg *,.bit-svg,.bit-gear-in,.bit-gear-out,.bit-bubble{animation:none !important}.bit-bubble{opacity:1}.bit-svg *{transition:none !important}}
`

/** The mouth for a state: open while calling out, chewing while munching, a wobble when puzzled, a smile otherwise. */
function Mouth({ state }: { state: BitState }) {
  if (state === 'confused') return <path d="M38 36 Q48 32 58 36" stroke="var(--foreground)" strokeWidth="1.6" fill="none" strokeLinecap="round" />
  if (state === 'shout') return <ellipse cx="48" cy="36.5" rx="3.4" ry="3.2" fill="var(--foreground)" />
  if (state === 'munch') return <path className="bit-chew" d="M43 35.5 Q48 40 53 35.5 Q48 37 43 35.5 Z" fill="var(--foreground)" stroke="var(--foreground)" strokeWidth="1" strokeLinejoin="round" />
  return <path d="M41 35 Q48 39 55 35" stroke="var(--foreground)" strokeWidth="1.6" fill="none" strokeLinecap="round" />
}

/** Bit, the agent's avatar: an SVG robot that bobs, flies, grabs, twists, scans, claps, calls out, stamps, watches, celebrates and
 * shrugs, with one prop at a time on its hand anchor and a hat on its head (the prop's own hat while it is in hand, else `hat`).
 * A new hat drops on as the old one pops off. With `reduced` motion the prop is a small badge instead and nothing animates;
 * `docked`, he rests small in his dock. Inside a box marked `data-bit-face="left"` (the presence layer mirrors him there) his
 * eyes still follow the pointer the right way. `rootRef` is the element the player moves; `size` is its pixel size. */
export function Bit({ state = 'idle', gear = null, hat = null, reduced = false, docked = false, size = 64, rootRef }: { state?: BitState; gear?: GearId | null; hat?: HatId | null; reduced?: boolean; docked?: boolean; size?: number; rootRef?: Ref<HTMLDivElement> }) {
  const id = useId().replace(/:/g, '')
  // The prop in hand and the one being put away, so a swap holsters before it draws.
  const [shown, setShown] = useState<{ now: GearId | null; away: GearId | null }>({ now: gear, away: null })
  const last = useRef(gear)
  useEffect(() => {
    if (last.current === gear) return
    const away = last.current
    last.current = gear
    setShown({ now: gear, away })
    if (!away) return
    const timer = setTimeout(() => setShown((current) => ({ ...current, away: null })), 240)
    return () => clearTimeout(timer)
  }, [gear])
  // The hat on the head and the one coming off; the first one is simply there, later ones drop on.
  const worn = (gear ? GEAR[gear].hat : undefined) ?? hat
  const [hats, setHats] = useState<{ now: HatId | null; away: HatId | null; swapped: boolean }>({ now: worn, away: null, swapped: false })
  const lastHat = useRef(worn)
  useEffect(() => {
    if (lastHat.current === worn) return
    const away = lastHat.current
    lastHat.current = worn
    setHats({ now: worn, away, swapped: true })
    if (!away) return
    const timer = setTimeout(() => setHats((current) => ({ ...current, away: null })), 340)
    return () => clearTimeout(timer)
  }, [worn])
  // At rest Bit's eyes follow the cursor; while it acts the player aims them at the target (CSS variables inherited from its box).
  const svg = useRef<SVGSVGElement>(null)
  useEffect(() => {
    const element = svg.current
    if (!element) return
    if (state !== 'idle' || reduced) { element.style.removeProperty('--bit-gx'); element.style.removeProperty('--bit-gy'); return }
    let last = 0
    const look = (event: PointerEvent) => {
      if (event.timeStamp - last < 90) return
      last = event.timeStamp
      const box = element.getBoundingClientRect()
      const dx = event.clientX - (box.left + box.width / 2), dy = event.clientY - (box.top + box.height * 0.3)
      const norm = Math.max(1, Math.hypot(dx, dy) / 40)
      // mirrored, a look to the right is drawn as a look to the left
      const flip = element.closest('[data-bit-face="left"]') ? -1 : 1
      element.style.setProperty('--bit-gx', String(Math.max(-2.2, Math.min(2.2, (flip * dx) / norm / 18))))
      element.style.setProperty('--bit-gy', String(Math.max(-1.6, Math.min(1.6, dy / norm / 24))))
    }
    window.addEventListener('pointermove', look, { passive: true })
    return () => { window.removeEventListener('pointermove', look); element.style.removeProperty('--bit-gx'); element.style.removeProperty('--bit-gy') }
  }, [state, reduced])
  const spec = shown.now ? GEAR[shown.now] : null
  const away = shown.away && !reduced ? GEAR[shown.away] : null
  const top = hats.now ? HATS[hats.now] : null
  const off = hats.away && !reduced ? HATS[hats.away] : null
  return <div ref={rootRef} className="bit" style={{ width: size, height: size }} role="img"
    aria-label={`Bit, ${POSE[state]}${spec ? ` with ${spec.label.toLowerCase()}` : ''}${top ? `, wearing ${top.label}` : ''}`}>
    <style>{CSS}</style>
    <svg ref={svg} className="bit-svg" viewBox="0 0 96 96" width={size} height={size} data-state={state} data-antenna={top?.antenna === 'hidden' ? 'hidden' : undefined} data-lamp={top?.lamp ? '' : undefined} data-docked={docked ? '' : undefined}>
      <defs>
        <linearGradient id={`${id}-beam`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="var(--primary)" stopOpacity="0.9" /><stop offset="1" stopColor="var(--primary)" stopOpacity="0" />
        </linearGradient>
      </defs>
      <ellipse cx="48" cy="90" rx="16" ry="3" fill="var(--foreground)" opacity="0.15" />
      {!reduced && spec?.Ground ? <spec.Ground /> : null}
      <g className="bit-bob">
        <path className="bit-flame" d="M42 76 Q48 96 54 76 Z" fill="var(--primary)" />
        <g className="bit-body">
          <rect x="34" y="46" width="28" height="30" rx="8" fill="var(--primary)" stroke="var(--foreground)" strokeWidth="1.6" />
          <circle cx="48" cy="60" r="4" fill="var(--background)" /><circle cx="48" cy="60" r="1.8" fill="var(--primary)" />
        </g>
        <g className="bit-arm-l">
          <path d="M34 52 L24 62" stroke="var(--foreground)" strokeWidth="4" strokeLinecap="round" />
          <circle className="bit-kernel" cx="24" cy="62" r="2.3" fill="var(--background)" stroke="var(--foreground)" strokeWidth="0.8" />
        </g>
        <g className="bit-arm">
          <path d="M62 52 L72 58" stroke="var(--foreground)" strokeWidth="4" strokeLinecap="round" />
          <circle cx="72" cy="58" r="4.2" fill="var(--background)" stroke="var(--foreground)" strokeWidth="1.6" />
          {!reduced && spec ? <g transform="translate(72 58)"><g className="bit-hand"><g key={`in-${shown.now}`} className="bit-gear-in"><spec.Hand /></g></g></g> : null}
          {away ? <g transform="translate(72 58)"><g className="bit-hand"><g key={`out-${shown.away}`} className="bit-gear-out"><away.Hand /></g></g></g> : null}
        </g>
        <polygon className="bit-beam" points="40,30 56,30 84,94 12,94" fill={`url(#${id}-beam)`} />
        {top?.lamp ? <polygon className="bit-lamp-beam" points="44,9 52,9 98,72 62,96" fill={`url(#${id}-beam)`} /> : null}
        <g className="bit-head">
          <rect x="28" y="12" width="40" height="30" rx="10" fill="var(--background)" stroke="var(--foreground)" strokeWidth="1.8" />
          {[40, 56].map((cx) => <g key={cx}>
            <g className="bit-eye"><circle cx={cx} cy="27" r="3.6" fill="var(--primary)" /><circle className="bit-pupil" cx={cx} cy="27" r="1.4" fill="var(--background)" /></g>
            <path className="bit-happy" d={`M${cx - 3.8} 28.5 Q${cx} 22 ${cx + 3.8} 28.5`} stroke="var(--primary)" strokeWidth="2.2" fill="none" strokeLinecap="round" />
          </g>)}
          <path className="bit-brow" d="M35 20 L44 23 M61 20 L52 23" stroke="var(--foreground)" strokeWidth="1.6" strokeLinecap="round" />
          <Mouth state={state} />
          {!reduced && spec?.Worn ? <spec.Worn /> : null}
          {top ? <g key={`on-${hats.now}`} className={hats.swapped && !reduced ? 'bit-hat-on' : undefined}><top.Art /></g> : null}
          {off ? <g key={`off-${hats.away}`} className="bit-hat-off"><off.Art /></g> : null}
          <g className="bit-antenna"><path d="M48 12 V6" stroke="var(--foreground)" strokeWidth="2" strokeLinecap="round" /><circle cx="48" cy="4.5" r="3" fill="var(--primary)" /></g>
        </g>
        <g className="bit-think">
          <circle cx="62" cy="6" r="1.6" fill="var(--background)" stroke="var(--foreground)" strokeWidth="1" /><circle cx="67" cy="-1" r="2.4" fill="var(--background)" stroke="var(--foreground)" strokeWidth="1" />
          <ellipse cx="80" cy="-12" rx="19" ry="9.5" fill="var(--background)" stroke="var(--foreground)" strokeWidth="1.2" />
          {[71, 78, 85].map((cx, i) => <circle key={cx} className="bit-dot" style={{ animationDelay: `${i * 0.18}s` }} cx={cx} cy="-12" r="1.9" fill="var(--primary)" />)}
          <g className="bit-cog"><circle cx="93" cy="-12" r="3.1" fill="none" stroke="var(--muted-foreground)" strokeWidth="2.2" strokeDasharray="1.9 1.5" /><circle cx="93" cy="-12" r="1.2" fill="var(--muted-foreground)" /></g>
        </g>
        <text className="bit-qmark" x="68" y="14" fontSize="16" fontWeight="700" fill="var(--primary)">?</text>
        <g className="bit-confetti">
          <circle cx="24" cy="18" r="2.4" fill="var(--primary)" /><circle cx="74" cy="12" r="2.4" fill="var(--foreground)" /><rect x="16" y="34" width="4" height="4" fill="var(--muted-foreground)" /><rect x="78" y="32" width="4" height="4" fill="var(--primary)" />
        </g>
      </g>
      {reduced && spec ? <g transform="translate(80 84) scale(.55)"><circle cx="0" cy="-12" r="17" fill="var(--background)" stroke="var(--foreground)" strokeWidth="2" /><g transform="translate(0 6)">{spec.Badge ? <spec.Badge /> : <spec.Hand />}</g></g> : null}
    </svg>
  </div>
}
