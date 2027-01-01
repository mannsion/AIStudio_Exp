/**
 * The one picture viewer. Every picture popup and large view uses it; a plugin passes the picture, its
 * metadata and its own buttons, and keeps only what is its own (which picture is shown, what stepping and deleting do).
 *
 *   const metadata = useQuery(pictureMetadataQuery(ref)).data ?? null          // B3: ~/lib/pictures/api
 *   openPictureWindow(host, { id: 'my-viewer', title: 'Image', size: pictureWindowSize(policies), content: <Mine /> })
 *   // inside Mine, which re-renders as the shown picture changes:
 *   <PictureViewer src={pictureUrl(ref)} metadata={metadata} title={label} steps={{ previous, next, index, total }}
 *     drag={[dragged]} onDelete={remove} actions={<Button …/>} />
 *
 * - `PictureViewer` fills its parent (h-full) and owns zoom, overlay layers, the details panel (remembered) and keys:
 *   ← → step, Del deletes, 0/F fit, 1 actual size, + − zoom, M details. It ignores keys typed into fields.
 * - `PictureDetails` is that panel: tabs Judge, Vision, Made, Origin, and `{}`, which opens the whole record as JSON in a floating
 *   window (`openPictureJson`). Raw JSON is never shown inline. A page with a side pane of its own puts the same tabs there
 *   (`pictureDetailTabs`, `PictureDetailsBody`, `PictureJsonButton`) and gives its viewer `details={false}` (Image › Edit › Detail).
 * - `PictureJson` is the JSON view itself (`extra`: the plugin's own record to show with it), a metadata window's content.
 * - `PictureThumb` is the strip/picker tile (shape kept; `onOpen` makes it a button, `drag` makes it draggable).
 * - The vision overlay and panel read `metadata.vision` (`~/components/vision`: `VisionOverlay record`, `VisionPanel record`).
 */
export { PictureViewer } from './picture-viewer'
export type { PictureSteps } from './picture-viewer'
export { openPictureJson, PictureDetails, PictureDetailsBody, PictureJson, PictureJsonButton, pictureDetailTabs } from './metadata-view'
export type { PictureDetailsTab } from './metadata-view'
export { PictureThumb } from './thumb'
export { PictureOverlay } from './picture-overlay'
export { openPictureWindow, pictureWindowSize } from './window'
export type { PictureWindowSize } from './window'
