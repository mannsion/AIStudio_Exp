/** Clipboard with a filled form. */
export function Clipboard() {
  return <g strokeLinecap="round" strokeLinejoin="round">
    <rect x="-9" y="-24" width="18" height="24" rx="3" fill="var(--background)" stroke="var(--foreground)" strokeWidth="1.4" />
    <rect x="-4" y="-27" width="8" height="5" rx="1.5" fill="var(--muted-foreground)" stroke="var(--foreground)" strokeWidth="1" />
    <path d="M-5 -16 H5 M-5 -11 H5 M-5 -6 H1" stroke="var(--primary)" strokeWidth="1.5" />
  </g>
}
