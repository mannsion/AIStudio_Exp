"""
AIStudio Qwen3-TTS ComfyUI node (`AIStudioQwen3TTSRun`).
Unloads ComfyUI's cached models on the active GPU, resolves uploaded audio inputs through
`folder_paths.get_annotated_filepath`, and executes `worker.py` inside `/opt/qwen3tts-venv`
(Qwen3-TTS's exact pinned `transformers==4.57.3` + `qwen-tts==0.1.1` stack, zero conflict with
ComfyUI's `transformers 5.x` venv and 100% VRAM release on exit).
"""
import json
import os
import random
import subprocess
import time
from pathlib import Path

import comfy.model_management as mm
import folder_paths
from comfy.utils import ProgressBar

WORKER_PYTHON = '/opt/qwen3tts-venv/bin/python'
WORKER_SCRIPT = str(Path(__file__).resolve().parent / 'worker.py')
MAX_UPLOADS = 16


class AIStudioQwen3TTSRun:
    @classmethod
    def INPUT_TYPES(cls):
        optional = {
            'upload_names_json': ('STRING', {'default': '[]', 'multiline': False}),
        }
        for i in range(MAX_UPLOADS):
            optional[f'upload_{i}'] = ('STRING', {'default': '', 'multiline': False})
        return {
            'required': {
                'tool': (['generate', 'dialogue', 'postprocess', 'analyze', 'tokenize'], {'default': 'generate'}),
                'args_json': ('STRING', {'default': '{}', 'multiline': True}),
                'output_prefix': ('STRING', {'default': 'aistudio_sound'}),
            },
            'optional': optional,
        }

    RETURN_TYPES = ()
    FUNCTION = 'run'
    OUTPUT_NODE = True
    CATEGORY = 'AIStudio/Sound'

    def run(self, tool, args_json, output_prefix, upload_names_json='[]', **kwargs):
        args = json.loads(args_json or '{}')
        upload_names = json.loads(upload_names_json or '[]')
        input_paths = {}
        for idx, logical_name in enumerate(upload_names[:MAX_UPLOADS]):
            annotated = str(kwargs.get(f'upload_{idx}') or '').strip()
            if annotated:
                input_paths[str(logical_name)] = folder_paths.get_annotated_filepath(annotated)

        out_root = Path(folder_paths.get_output_directory())
        run_sub = f'{output_prefix}_{int(time.time() * 1000)}_{random.randint(1000, 9999)}'
        out_dir = out_root / run_sub
        out_dir.mkdir(parents=True, exist_ok=True)

        # Free ComfyUI's VRAM on this GPU before Qwen3-TTS loads (e.g. after an image/video job)
        mm.unload_all_models()
        mm.soft_empty_cache()

        spec_path = out_dir / '_job.json'
        spec_path.write_text(json.dumps({
            'tool': tool,
            'args': args,
            'out_dir': str(out_dir),
            'input_paths': input_paths,
        }), encoding='utf-8')

        env = os.environ.copy()
        env['HF_HUB_OFFLINE'] = '1'
        env['TRANSFORMERS_OFFLINE'] = '1'
        env['PYTHONUNBUFFERED'] = '1'

        pbar = ProgressBar(100)
        proc = subprocess.Popen(
            [WORKER_PYTHON, WORKER_SCRIPT, str(spec_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.strip()
                if line.startswith('@@'):
                    try:
                        msg = json.loads(line[2:])
                        val = max(0, min(100, int(msg.get('value', 0))))
                        pbar.update_absolute(val)
                    except Exception:
                        pass
                if mm.processing_interrupted():
                    proc.terminate()
                    proc.wait(timeout=5)
                    raise mm.InterruptProcessingException()
            stderr = proc.stderr.read() if proc.stderr else ''
            rc = proc.wait()
            if rc != 0:
                last_err = ''
                for err_line in reversed(stderr.splitlines()):
                    if err_line.strip().startswith('ERROR:'):
                        last_err = err_line.strip()[6:].strip()
                        break
                raise RuntimeError(last_err or stderr.strip().splitlines()[-1] if stderr.strip() else f'Qwen3-TTS worker exited with code {rc}.')
        finally:
            try:
                spec_path.unlink(missing_ok=True)
            except Exception:
                pass
            if proc.poll() is None:
                proc.kill()

        result_path = out_dir / 'result.json'
        if not result_path.exists():
            raise RuntimeError('Qwen3-TTS worker finished without writing result.json.')
        payload = json.loads(result_path.read_text(encoding='utf-8'))

        referenced = []
        def gather(obj):
            if isinstance(obj, list):
                for item in obj:
                    gather(item)
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    if k in ('file', 'exportFile') and isinstance(v, str) and v and v not in referenced:
                        referenced.append(v)
                    else:
                        gather(v)
        gather(payload)

        ui_files = [{'filename': 'result.json', 'subfolder': run_sub, 'type': 'output'}]
        for fname in referenced:
            if (out_dir / fname).exists():
                ui_files.append({'filename': fname, 'subfolder': run_sub, 'type': 'output'})
        pbar.update_absolute(100)
        return {'ui': {'aistudio_sound': ui_files}}


NODE_CLASS_MAPPINGS = {'AIStudioQwen3TTSRun': AIStudioQwen3TTSRun}
NODE_DISPLAY_NAME_MAPPINGS = {'AIStudioQwen3TTSRun': 'AIStudio Qwen3-TTS'}
