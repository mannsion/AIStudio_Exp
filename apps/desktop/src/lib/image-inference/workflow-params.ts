import { registerSetupParams } from '../picture-setup/fields'

/**
 * The workflow parameters a picture setup may set, per engine (lib/picture-setup `registerSetupParams`): each is an input the
 * engine's ComfyUI workflows declare, offered in every setup editor under Advanced and sent with the run when set
 * (lib/image-inference/plan.ts `setupParameters`). Imported for its registrations by the planners and the editor.
 */
registerSetupParams('image-inference', [
  { name: 'krea_pose_model', label: 'Krea pose control', kind: 'choice', engines: ['krea2'], default: 'off', options: [{ value: 'off', label: 'Off' }, { value: 'adhit', label: 'Adhit PoseBridge' }], help: 'Use the Adhit pose runtime for generation. Uses its own Turbo model, text encoder and VAE with fixed eight-step sampling. Clear style LoRAs and sampling overrides.' },
  { name: 'krea_pose_strength', label: 'Krea pose strength', kind: 'number', engines: ['krea2'], default: 1, min: 0.01, max: 2, step: 0.01, help: 'How strongly Adhit follows the pose, from 0.01 to 2.' },
  { name: 'krea_pose_json', label: 'Krea pose JSON', kind: 'text', engines: ['krea2'], default: '', help: 'OpenPose JSON with canvas_width, canvas_height and people[].pose_keypoints_2d. Used when Adhit PoseBridge is selected.' },
  {
    name: 'slg', label: 'Skip-layer guidance', kind: 'toggle', engines: ['moss-image'], default: false,
    help: 'Skips DiT layer 22 for the first half of the steps (SkipLayerGuidanceDiTSimple, end 0.5). Off in the official MOSS-Image template; PornMaster Moss and other community checkpoints built on the author\'s workflow expect it on (off, their colours wash out).',
  },
  {
    name: 'magic_prompt', label: 'Magic prompt', kind: 'toggle', engines: ['ideogram46'], default: true,
    help: 'Expands plain prompts into structured Ideogram 4.6 JSON captions via the Qwen3-VL-8B magic prompt LoRA. Disable when sending an exact JSON caption.',
  },
  {
    name: 'snapback', label: 'Edit snapback', kind: 'toggle', engines: ['ideogram46'], default: true,
    help: 'Blends unchanged background pixels back to the source image after Ideogram 4.6 edits so unedited areas do not drift across turns.',
  },
  {
    name: 'turbo', label: '8-step turbo LoRA', kind: 'toggle', engines: ['sensenova-u16'], default: true,
    help: 'Applies the SenseNova-U1.6 8-step distillation LoRA (8 steps at cfg 1.0). Turn off with 50 steps at cfg 4.0 for maximum text precision.',
  },
  {
    name: 'self_correction', label: 'Self-correction loop', kind: 'toggle', engines: ['sensenova-u16'], default: false,
    help: 'Enables SenseNova-U1.6\'s interleaved visual review loop (up to 5 passes) to automatically spot and re-render garbled text or prompt misses.',
  },
])
