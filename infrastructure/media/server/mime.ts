const types: Record<string, string> = {
  png: 'image/png',
  jpg: 'image/jpeg',
  jpeg: 'image/jpeg',
  webp: 'image/webp',
  mp4: 'video/mp4',
  m4v: 'video/mp4',
  mov: 'video/quicktime',
  mkv: 'video/x-matroska',
  webm: 'video/webm',
  json: 'application/json',
  m4a: 'audio/mp4',
  wav: 'audio/wav',
}

export function mimeFor(name: string): string {
  const dot = name.lastIndexOf('.')
  return (dot >= 0 && types[name.slice(dot + 1).toLowerCase()]) || 'application/octet-stream'
}
