/**
 * Picture jobs: any image engine's picture into any store, one way. A feature describes the picture
 * (`PictureJob`: generate, edit, enhance, cutout), `createPictureRunner(...).run(job, hooks)` resolves the engine, plans,
 * fetches the engine's files, runs the shared image runner and gives the finished PNG to the feature's `save`; vision is
 * queued on what it kept. The planners are pure (`./plan.ts`) and shared with Image › Make and Image › Edit, sizes are in
 * `./size.ts`.
 */
export { createPictureRunner, defaultPictureDeps, type PictureJobDeps, type PictureRunner } from './run'
export { checkDeclared, extrasOf, KEYFRAME_REFERENCES, MAX_REFERENCES, planContextOf, planEditRun, planEnhanceRun, planGenerate, resultOf, sentParameters, type PlanContext, type Prepared } from './plan'
export { enhanceBox, generationSize, shapeOfAspect, type Bounds, type Size } from './size'
export { workingSource } from './source'
export type { CutoutJob, EditJob, EnhanceJob, GenerateJob, PictureControl, PictureHooks, PictureInput, PictureJob, PictureResult } from './types'
