/** A megaphone held by its handle, its bell pointing right: the sound waves of a shout leave from the bell. */
export function Megaphone() {
  return <g strokeLinecap="round" strokeLinejoin="round">
    <path d="M0 2 V-3.2" stroke="var(--foreground)" strokeWidth="3" />
    <path d="M-4 -8.5 L4 -9 L17 -15.5 L17 3.5 L4 -3 L-4 -3.5 Z" fill="var(--primary)" stroke="var(--foreground)" strokeWidth="1.3" />
    <path d="M7.5 -10.6 V-1.4" stroke="var(--background)" strokeWidth="1" opacity="0.6" />
    <ellipse cx="17" cy="-6" rx="2.8" ry="9.5" fill="var(--background)" stroke="var(--foreground)" strokeWidth="1.3" />
    <rect x="-7.5" y="-8.3" width="4" height="4.6" rx="1.2" fill="var(--foreground)" />
  </g>
}
