/** A hard hat for building things (assembling a film): a ridged dome with a short brim. */
export function HardHat() {
  return <g strokeLinecap="round" strokeLinejoin="round">
    <path d="M26 17 C26 5 35 2 48 2 C61 2 70 5 70 17 Z" fill="var(--primary)" stroke="var(--foreground)" strokeWidth="1.4" />
    <path d="M48 2.4 V15.5" stroke="var(--foreground)" strokeWidth="1.3" />
    <path d="M39.5 3.6 C37.5 8 37 12 37.5 16 M56.5 3.6 C58.5 8 59 12 58.5 16" stroke="var(--foreground)" strokeWidth="0.9" fill="none" opacity="0.55" />
    <path d="M31 9.5 C33 6.5 36 5 40 4.3" stroke="var(--background)" strokeWidth="1.2" fill="none" opacity="0.55" />
    <path d="M20.5 17.6 C34 15 62 15 75.5 17.6" stroke="var(--foreground)" strokeWidth="3.2" fill="none" />
  </g>
}
