/**
 * Pictures across plugins (src/lib/pictures/types.ts): a plugin imports this module and nothing else. It registers its
 * adapters (`registerPictureAdapter`), and everything that handles another plugin's picture (vision, the judge, copies,
 * the generic picture routes and the `picture` attachment) goes through `readPicture`, `updatePicture` and `copyInto`.
 */
export type { PictureAdapter } from './types'
export { copyInto, pictureAdapter, pictureAt, pictureMetadata, readPicture, registerPictureAdapter, updatePicture } from './registry'
export { describePicture, pictureAttachment } from './attachment'
