/** Headphones for sound work: a band over the top and a cup over each side of the head; the antenna stands in front of the band. */
export function Headphones() {
  return <g strokeLinecap="round" strokeLinejoin="round">
    <path d="M25 26 C24 3 72 3 71 26" stroke="var(--foreground)" strokeWidth="2.8" fill="none" />
    <rect x="20.5" y="19" width="9.5" height="16" rx="4.2" fill="var(--primary)" stroke="var(--foreground)" strokeWidth="1.4" />
    <rect x="66" y="19" width="9.5" height="16" rx="4.2" fill="var(--primary)" stroke="var(--foreground)" strokeWidth="1.4" />
    <rect x="27.6" y="20.5" width="2.4" height="13" rx="1.2" fill="var(--muted)" />
    <rect x="66" y="20.5" width="2.4" height="13" rx="1.2" fill="var(--muted)" />
  </g>
}
