"""Live (research step 13): ARDY, the autoregressive motion model, behind a small server. ARDY has no network API (only its own viser GUI),
so this runs the GUI's generation loop (scripts/interactive_demo/generation.py: _get_history_motion and _generate_step) without the GUI and
streams the poses it makes. The container listens on port 8000 until it is killed:

  GET  /health   {"ok", "ready", "fps", "joints", ...}
  WS   /live     first message {"type":"skeleton", "joints", "parents", "rest", "fps", ...}; then one message per frame at 30 fps
                 {"type":"frame", "t": seconds, "frame": n, "root": [x,y,z], "rotations": [[x,y,z,w] per joint]}
  client says    {"text": "A person walks."}                    new words, taking hold at once
                 {"waypoint": {"x": 2, "z": 3, "speed": 1.4}}   append a ground point to walk to (metres, Y up, start faces +Z)
                 {"waypoints": [{"x":..,"z":..}, ...]}          replace the whole queue
                 {"velocity": [vx, vz]}                         steer by a ground speed in m/s (keyboard); null lets go; zero stops
                 {"clear": true}                                forget waypoints and velocity

Rotations are parent-relative quaternions (XYZW) of the 30 SOMA joints; the root is the Hips position in metres. Generation is torch eager
(a TensorRT plan or torch.compile would be built on every start, as nothing persists), so the step time is measured and the splice point
runs ahead of playback by that much (the GUI's Replan Buffer, adapted)."""
import asyncio
import json
import math
import os
import threading
import time

from engine_job import OUT, hf_cache, hf_dir, log, main, say

PORT = 8000
ARDY_MODEL = 'nvidia/ARDY-SOMA-RP-30FPS-Horizon60'
LLAMA = 'NousResearch/Meta-Llama-3-8B-Instruct'
MNTP = 'McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp'
SUPERVISED = 'McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised'
CHECKPOINTS = '/tmp/ardy-checkpoints'
ENCODERS = '/tmp/text-encoders'
MAX_SPEED = 6.0
VELOCITY_HORIZON = 2.0  # seconds a steered root is projected ahead (VELOCITY_TRANSITION_DURATION in the GUI)
VELOCITY_WAYPOINT_EVERY = 10  # frames between the projected points (TARGET_VELOCITY_GOAL_FRAME_INTERVAL)


def prepare_files():
    """The upstream asks for gated Llama by name: its adapters are laid out in /tmp with the adapter's base pointed at the ungated copy,
    and the model folder is linked under the name load_model looks for."""
    os.makedirs(CHECKPOINTS, exist_ok=True)
    link = f"{CHECKPOINTS}/{ARDY_MODEL.split('/')[1]}"
    if not os.path.exists(link):
        os.symlink(hf_dir(ARDY_MODEL), link)
    base = hf_dir(LLAMA)
    for repo in (MNTP, SUPERVISED):
        source, target = hf_dir(repo), f'{ENCODERS}/{repo}'
        if not os.path.isdir(source):
            raise RuntimeError(f'{repo} is not in the model view ({source}).')
        os.makedirs(target, exist_ok=True)
        for name in os.listdir(source):
            if name == 'adapter_config.json':
                text = open(f'{source}/{name}').read()
                patched = text.replace('"meta-llama/Meta-Llama-3-8B-Instruct"', json.dumps(base))
                if patched == text:
                    raise RuntimeError(f'{repo}: adapter_config.json does not name meta-llama/Meta-Llama-3-8B-Instruct; the ungated copy cannot be pointed in.')
                open(f'{target}/{name}', 'w').write(patched)
            elif not os.path.exists(f'{target}/{name}'):
                os.symlink(f'{source}/{name}', f'{target}/{name}')
    os.environ.update(CHECKPOINTS_DIR=CHECKPOINTS, TEXT_ENCODERS_DIR=ENCODERS, TEXT_ENCODER_MODE='local', LOCAL_CACHE='true')
    return base


def window_frames(history_length, horizon, patch, max_window, history_start, max_constraint, future_crop):
    """scripts/interactive_demo/window_budget.py: how many frames of the sequence the model sees in one step."""
    frames = history_length + horizon
    if max_constraint is not None:
        frames = max(frames, max_constraint - history_start + 1)
        frames = min(frames, future_crop + history_length + horizon)
        frames = math.ceil(frames / patch) * patch
    return max(min(frames, max_window), history_length + horizon)


class Live:
    def __init__(self, a, loop):
        self.a = a
        self.loop = loop
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stop = False
        self.ready = False
        self.ready_event = asyncio.Event()
        self.clients = set()
        self.skeleton_message = None
        self.failure = None
        # the cut of motion that exists: absolute frame numbers start at `base`; `sent` is the next one to play
        self.base = 0
        self.sent = 0
        self.q = None  # [T, J, 4] XYZW, local
        self.root = None  # [T, 3]
        self.motion = None  # normalized features [1, T, D] on the card (worker only)
        # what the client asked for
        self.pending_text = str(a.get('text') or 'A person stands still, breathing calmly.')
        self.text_feat = None
        self.waypoints = []  # {'x','z','speed','frame'?}
        self.velocity = None  # (vx, vz)
        self.dirty = True
        self.step_seconds = 0.5
        self.steps = 0
        self.stalls = 0

    # ---- the client's words -------------------------------------------------------------------------------------------------------------------------
    def command(self, data):
        if not isinstance(data, dict):
            return 'A message is a JSON object.'
        with self.lock:
            if data.get('clear'):
                self.waypoints, self.velocity = [], None
            if isinstance(data.get('text'), str) and data['text'].strip():
                self.pending_text = data['text'].strip()
            if 'waypoints' in data and isinstance(data['waypoints'], list):
                self.waypoints = []
                self.velocity = None
                for item in data['waypoints']:
                    self._add_waypoint(item)
            if data.get('waypoint') is not None:
                self.velocity = None
                self._add_waypoint(data['waypoint'])
            if 'velocity' in data:
                value = data['velocity']
                if value is None:
                    self.velocity = None
                else:
                    x, z = (value['x'], value['z']) if isinstance(value, dict) else (value[0], value[-1])
                    speed = math.hypot(float(x), float(z))
                    scale = MAX_SPEED / speed if speed > MAX_SPEED else 1.0
                    self.velocity = (float(x) * scale, float(z) * scale)
                    self.waypoints = []
            self.dirty = True
        self.wake.set()
        return None

    def _add_waypoint(self, item):
        if isinstance(item, (list, tuple)):
            item = {'x': item[0], 'z': item[-1]}
        self.waypoints.append({'x': float(item['x']), 'z': float(item['z']), 'speed': min(MAX_SPEED, max(0.2, float(item.get('speed', 1.4))))})

    # ---- the worker: the GUI's generation loop -----------------------------------------------------------------------------------------------------
    def load(self):
        import torch
        from ardy.constraints import Root2DConstraintSet
        from ardy.geometry import matrix_to_quaternion
        from ardy.model.load_model import load_model, load_text_encoder
        from ardy.postprocess import post_process_motion
        from ardy.tools import seed_everything
        self.torch, self.Root2D, self.to_quat, self.post_process = torch, Root2DConstraintSet, matrix_to_quaternion, post_process_motion
        say('Setting up the text encoder', 0, 4)
        prepare_files()
        self.device = 'cuda:0'
        seed_everything(int(self.a.get('seed', 2)))
        say('Loading the text encoder (Llama-3 8B)', 1, 4)
        text_encoder = load_text_encoder(mode='local', device=self.device)
        say('Loading ARDY', 2, 4)
        self.model = load_model('soma', device=self.device, text_encoder=text_encoder, checkpoints_dir=CHECKPOINTS)
        self.text_encoder = text_encoder
        m = self.model
        self.rep = m.motion_rep
        self.skeleton = self.rep.skeleton
        self.fps = int(round(self.rep.fps))
        self.patch = m.denoiser.num_frames_per_token
        self.horizon = m.gen_horizon_len
        self.max_window = (10 * self.fps // self.patch) * self.patch
        crop_max = ((self.max_window - self.horizon) // self.patch) * self.patch
        self.history_crop = max(self.patch, min(crop_max, int(self.a.get('historyCrop', self.patch)) // self.patch * self.patch))
        self.future_crop = max(0, min(crop_max, int(self.a.get('futureCrop', 60)) // self.patch * self.patch))
        self.denoise = max(1, min(int(self.a.get('steps', m.diffusion.num_base_steps)), m.diffusion.num_base_steps))
        cfg = self.a.get('cfg', [2.0, 2.0])
        self.cfg = (float(cfg[0]), float(cfg[1]))
        self.postprocess = bool(self.a.get('postprocess', False))
        self.start = torch.tensor([[float(x) for x in self.a.get('position', [0.0, 0.0, 0.0])[:3]]], dtype=torch.float32, device=self.device)
        self.heading = torch.full((1,), math.radians(float(self.a.get('heading', 0.0))), dtype=torch.float32, device=self.device)
        names = list(self.skeleton.bone_order_names)
        rest = getattr(self.skeleton, 'neutral_joints', None)
        self.skeleton_message = json.dumps({
            'type': 'skeleton', 'joints': names, 'parents': [int(p) for p in self.skeleton.joint_parents.tolist()], 'root': names[self.skeleton.root_idx],
            'rest': None if rest is None else [[round(float(v), 5) for v in row] for row in rest.cpu().tolist()],
            'fps': self.fps, 'up': 'y', 'forward': '+z', 'units': 'metres',
            'rotations': 'parent-relative quaternions, XYZW', 'steps': self.denoise, 'text': self.pending_text,
        })

    def encode(self):
        with self.lock:
            text, self.pending_text = self.pending_text, None
        if text is None:
            return
        feat, _ = self.text_encoder([text])
        self.text_feat = feat.to(self.device)
        self.current_text = text

    def history(self, sent_local, buffer):
        """_get_history_motion: the window of what is already settled that the next step continues from."""
        length_now = 0 if self.motion is None else self.motion.shape[1]
        end = min(length_now - 1, sent_local + buffer)
        if length_now >= self.patch:
            end = max(end, self.patch - 1)
        length = min(end + 1, self.history_crop) // self.patch * self.patch
        start = max(0, end - length + 1)
        return start, end, length

    def constraints(self, end_local):
        """The ground points ahead of the splice point as (local frame, x, z): the waypoints, or a steered root projected a few seconds on."""
        points = []
        if self.root is None or end_local < 0:
            return points
        end_abs = end_local + self.base
        with self.lock:
            velocity = self.velocity
            if velocity is None:
                x, z, frame = float(self.root[end_local][0]), float(self.root[end_local][2]), end_abs
                kept = []
                for waypoint in self.waypoints:
                    if 'frame' not in waypoint:
                        distance = math.hypot(waypoint['x'] - x, waypoint['z'] - z)
                        waypoint['frame'] = frame + max(self.patch, math.ceil(distance / waypoint['speed'] * self.fps))
                    x, z, frame = waypoint['x'], waypoint['z'], waypoint['frame']
                    if waypoint['frame'] > end_abs:
                        kept.append(waypoint)
                        points.append((waypoint['frame'] - self.base, waypoint['x'], waypoint['z']))
                self.waypoints[:] = kept  # arrival frames stay fixed from now on; the points the body has passed are forgotten
                return points
        position = self.root[end_local]
        previous = self.root[end_local - 1] if end_local > 0 else position
        current = ((position[0] - previous[0]) * self.fps, (position[2] - previous[2]) * self.fps)
        frames = int(self.fps * VELOCITY_HORIZON)
        x, z = float(position[0]), float(position[2])
        for i in range(1, frames + 1):
            alpha = min(1.0, i / frames)
            vx, vz = (1 - alpha) * current[0] + alpha * velocity[0], (1 - alpha) * current[1] + alpha * velocity[1]
            x, z = x + vx / self.fps, z + vz / self.fps
            if i % VELOCITY_WAYPOINT_EVERY == 0:
                points.append((end_local + i, x, z))
        return points

    def step(self):
        torch = self.torch
        began = time.time()
        self.encode()
        buffer = min(90, max(self.patch, math.ceil(self.step_seconds * self.fps) + 2))
        with self.lock:
            sent_local = self.sent - self.base
            dirty, self.dirty = self.dirty, False
        start, end, length = self.history(sent_local, buffer)
        history = None if length == 0 else self.motion[:, start:end + 1]
        points = [p for p in self.constraints(end) if p[0] > end] if history is not None else []
        frames = window_frames(length, self.horizon, self.patch, self.max_window, start, max([p[0] for p in points]) if points else None, self.future_crop)
        points = [p for p in points if p[0] - start < frames]
        mask = observed = None
        model_constraints = []
        if points:
            indices = torch.tensor([p[0] - start for p in points])
            ground = torch.tensor([[p[1], p[2]] for p in points], dtype=torch.float32, device=self.device)
            model_constraints = [self.Root2D(self.skeleton, indices, ground)]
            observed, mask = self.rep.create_conditions_from_constraints(model_constraints, length=frames, to_normalize=False, device=self.device)
            observed = (self.rep.normalize(observed) * mask)[None]
            mask = mask[None]
            mask[:, :length] = 0.0
            observed[:, :length] = 0.0
        text_pad = torch.ones(1, self.text_feat.shape[1], dtype=torch.bool, device=self.device)
        with torch.no_grad():
            samples = self.model.autoregressive_step(
                num_frames=frames, num_denoising_steps=self.denoise, motion_mask=mask, observed_motion=observed, cfg_weight=self.cfg,
                texts=None, text_feat=self.text_feat, text_pad_mask=text_pad, init_history_sequence=history,
                init_global_translation=self.start if history is None else None, init_first_heading_angle=self.heading if history is None else None)
            out = self.rep.inverse(self.rep.unnormalize(samples), is_normalized=False)
            local_rot, root = out['local_rot_mats'], out['root_positions']
            if self.postprocess and model_constraints:
                for constraint in model_constraints:
                    constraint.frame_indices = constraint.frame_indices - length
                try:
                    fixed = self.post_process(local_rot[:, length:], root[:, length:], out['foot_contacts'][:, length:], self.skeleton,
                                              constraint_lst=model_constraints, contact_threshold=0.5, root_margin=0.04)
                    local_rot[:, length:], root[:, length:] = fixed['local_rot_mats'], fixed['root_positions']
                    features = self.rep(local_joint_rots=fixed['local_rot_mats'], root_positions=fixed['root_positions'], to_normalize=False)
                    samples[:, length:] = self.rep.normalize(features)
                except Exception as error:
                    log(f'Post-processing skipped: {error}')
            wxyz = self.to_quat(local_rot[0, length:])
            quats = wxyz[..., [1, 2, 3, 0]].float().cpu().numpy()
            roots = root[0, length:].float().cpu().numpy()
        import numpy as np
        with self.lock:
            if history is None:
                self.motion, self.q, self.root = samples.clone(), quats, roots
            else:
                self.motion = torch.cat([self.motion[:, :end + 1], samples[:, length:]], dim=1)
                self.q = np.concatenate([self.q[:end + 1], quats])
                self.root = np.concatenate([self.root[:end + 1], roots])
            cut = (self.sent - self.base) - 60
            if cut > 240:
                self.motion, self.q, self.root = self.motion[:, cut:].clone(), self.q[cut:], self.root[cut:]
                self.base += cut
        if self.steps:  # the first step carries the card's warm-up and says nothing about the pace
            self.step_seconds = 0.6 * self.step_seconds + 0.4 * (time.time() - began)
        self.steps += 1
        if self.steps in (1, 2, 5) or self.steps % 50 == 0:
            log(f'step {self.steps}: {time.time() - began:.2f} s, splice {buffer} frames ahead, history {length}, {len(points)} ground points')

    def work(self):
        try:
            self.load()
            while not self.stop:
                with self.lock:
                    left = (0 if self.q is None else len(self.q)) - (self.sent - self.base)
                    due = self.dirty or self.q is None
                buffer = min(90, max(self.patch, math.ceil(self.step_seconds * self.fps) + 2))
                if not due and left > buffer + 6:
                    self.wake.wait(0.02)
                    self.wake.clear()
                    continue
                self.step()
                if not self.ready:
                    self.ready = True
                    say('Live: ready on port 8000', 4, 4)
                    self.loop.call_soon_threadsafe(self.ready_event.set)
        except BaseException as error:
            import traceback
            traceback.print_exc()
            self.failure = str(error) or type(error).__name__
            log(f'The live server stopped: {self.failure}')
            os._exit(1)

    # ---- the frames out ---------------------------------------------------------------------------------------------------------------------------
    def take(self):
        with self.lock:
            index = self.sent - self.base
            if self.q is None or index >= len(self.q):
                self.stalls += 1
                return None
            frame = self.sent
            message = {'type': 'frame', 't': round(frame / self.fps, 4), 'frame': frame,
                       'root': [round(float(v), 5) for v in self.root[index]],
                       'rotations': [[round(float(v), 5) for v in row] for row in self.q[index]]}
            self.sent += 1
        return json.dumps(message)

    async def pump(self):
        await self.ready_event.wait()
        interval = 1.0 / self.fps
        due = time.monotonic()
        while True:
            now = time.monotonic()
            if due > now:
                await asyncio.sleep(due - now)
            due = max(due + interval, time.monotonic() - 0.25)
            if not self.clients:
                due = time.monotonic() + interval
                continue
            frame = self.take()
            if frame is None:
                due = time.monotonic() + interval
                continue
            self.wake.set()
            for client in list(self.clients):
                try:
                    await client.send_str(frame)
                except (ConnectionError, RuntimeError):
                    self.clients.discard(client)


def serve(a):
    from aiohttp import WSMsgType, web

    async def run():
        live = Live(a, asyncio.get_running_loop())
        threading.Thread(target=live.work, daemon=True).start()

        async def health(request):
            return web.json_response({'ok': live.failure is None, 'ready': live.ready, 'fps': getattr(live, 'fps', None),
                                      'joints': getattr(live, 'skeleton', None) and live.skeleton.nbjoints, 'clients': len(live.clients),
                                      'stepSeconds': round(live.step_seconds, 3), 'steps': live.steps, 'stalls': live.stalls, 'error': live.failure})

        async def socket(request):
            ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 20)
            await ws.prepare(request)
            if not live.ready:
                await ws.send_str(json.dumps({'type': 'loading'}))
            await live.ready_event.wait()
            await ws.send_str(live.skeleton_message)
            live.clients.add(ws)
            try:
                async for message in ws:
                    if message.type == WSMsgType.TEXT:
                        try:
                            problem = live.command(json.loads(message.data))
                        except Exception as error:
                            problem = f'{type(error).__name__}: {error}'
                        if problem:
                            await ws.send_str(json.dumps({'type': 'error', 'error': problem}))
            finally:
                live.clients.discard(ws)
            return ws

        app = web.Application()
        app.add_routes([web.get('/health', health), web.get('/live', socket)])
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, '0.0.0.0', PORT).start()
        say('Starting the live server', 0, 4)
        await live.pump()

    asyncio.run(run())


def live(a):
    hf_cache()
    os.makedirs(OUT, exist_ok=True)
    serve(a)


if __name__ == '__main__':
    main({'live': live})
