/** A miner's helmet with a headlamp on its front, for the LoRA miner. Its beam shines while Bit works or scans: the avatar draws
 * the beam behind the head (`bit-lamp-beam`) and the lamp's glow here (`bit-lamp-glow`) lights up with it. */
export function MiningHelmet() {
  return <g strokeLinecap="round" strokeLinejoin="round">
    <path d="M25 17 C25 4 34 1 48 1 C62 1 71 4 71 17 Z" fill="var(--muted-foreground)" stroke="var(--foreground)" strokeWidth="1.4" />
    <path d="M31.5 9 C34 5.5 38.5 3.8 44 3.4" stroke="var(--background)" strokeWidth="1.2" fill="none" opacity="0.5" />
    <path d="M21 17.6 C34 15.2 62 15.2 75 17.6" stroke="var(--foreground)" strokeWidth="3" fill="none" />
    <rect x="42" y="4.6" width="12" height="8.4" rx="3" fill="var(--foreground)" />
    <circle className="bit-lamp-glow" cx="48" cy="8.8" r="7" fill="var(--primary)" />
    <circle cx="48" cy="8.8" r="3.1" fill="var(--primary)" stroke="var(--background)" strokeWidth="1.1" />
    <circle cx="47" cy="7.8" r="0.9" fill="var(--background)" />
  </g>
}
