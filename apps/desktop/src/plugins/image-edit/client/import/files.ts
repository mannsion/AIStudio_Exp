/**
 * Files and folders from the OS, as Image › Import takes them: dropped (a folder is walked with `webkitGetAsEntry`) or
 * chosen (`<input webkitdirectory>`). Each file keeps the folder it was in, as a path that starts at the folder dropped or
 * chosen ('' for a single file), so two dropped folders stay apart.
 */
export type PickedFile = { file: File; folder: string }

const IMAGE_NAME = /\.(png|jpe?g|webp|gif|bmp|avif)$/i
export const looksLikePicture = (file: File) => file.type.startsWith('image/') || IMAGE_NAME.test(file.name)

const fileOf = (entry: FileSystemFileEntry) => new Promise<File>((resolve, reject) => entry.file(resolve, reject))

async function walk(entry: FileSystemEntry, folder: string, out: PickedFile[]): Promise<void> {
  if (entry.isFile) {
    const file = await fileOf(entry as FileSystemFileEntry).catch(() => null)
    if (file) out.push({ file, folder })
    return
  }
  if (!entry.isDirectory) return
  const here = folder ? `${folder}/${entry.name}` : entry.name
  const reader = (entry as FileSystemDirectoryEntry).createReader()
  // a reader returns its entries in batches until it returns none
  for (;;) {
    const batch = await new Promise<FileSystemEntry[]>((resolve) => reader.readEntries(resolve, () => resolve([])))
    if (!batch.length) break
    for (const child of batch) await walk(child, here, out)
  }
}

/** Every picture file a drop carries, folders walked. Must be called inside the drop event (the entries die after it). */
export async function filesOfDrop(transfer: DataTransfer): Promise<PickedFile[]> {
  // entries are read synchronously, before the first await
  const entries = [...transfer.items].flatMap((item) => item.kind === 'file' ? [item.webkitGetAsEntry?.() ?? null] : [])
  const loose = [...transfer.files]
  const out: PickedFile[] = []
  if (entries.some(Boolean)) for (const entry of entries) { if (entry) await walk(entry, '', out) }
  else for (const file of loose) out.push({ file, folder: '' })
  return out.filter((item) => looksLikePicture(item.file))
}

/** Files chosen with the file or folder input. */
export function filesOfInput(list: FileList | null): PickedFile[] {
  return [...list ?? []].filter(looksLikePicture).map((file) => {
    const path = file.webkitRelativePath
    const cut = path.lastIndexOf('/')
    return { file, folder: cut > 0 ? path.slice(0, cut) : '' }
  })
}
