/** A party hat for a finished film: a striped cone worn at a tilt, with a pom-pom on top. */
export function PartyHat() {
  return <g transform="rotate(14 48 15)" strokeLinecap="round" strokeLinejoin="round">
    <path d="M38 15.5 L48.5 -12 L59 15.5 Z" fill="var(--primary)" stroke="var(--foreground)" strokeWidth="1.2" />
    <path d="M40.7 8.5 L55.6 6.5 M43.3 1.6 L52.9 0.3 M45.7 -4.8 L50.6 -5.5" stroke="var(--background)" strokeWidth="2" />
    <path d="M37.5 15.5 H59.5" stroke="var(--foreground)" strokeWidth="1.6" />
    <circle cx="48.5" cy="-13" r="3.2" fill="var(--background)" stroke="var(--foreground)" strokeWidth="1" />
  </g>
}
