/** Backpack: a pack with a flap and a strap, for hauling a download in. */
export function Backpack() {
  return <g strokeLinecap="round" strokeLinejoin="round">
    <rect x="-9" y="-20" width="18" height="20" rx="5" fill="var(--primary)" stroke="var(--foreground)" strokeWidth="1.2" />
    <path d="M-9 -12 H9" stroke="var(--foreground)" strokeWidth="1.2" fill="none" />
    <rect x="-4" y="-9" width="8" height="6" rx="2" fill="var(--background)" stroke="var(--foreground)" strokeWidth="1" />
    <path d="M-5 -20 Q0 -26 5 -20" stroke="var(--foreground)" strokeWidth="1.6" fill="none" />
  </g>
}
