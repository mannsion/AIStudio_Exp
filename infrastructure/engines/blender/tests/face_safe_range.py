# safe range of every face target on the anime-prior head: the largest weight at which no face of the head folds over, no edge is crushed or stretched, the skin does not enter the eyeball
import sys; sys.path.insert(0, '/tmp/claude-1000/-home-ryan--claude-spares-spare-JIzPGe/4886c0cb-efa2-4a0c-a67c-4b8910142f54/scratchpad/facew'); sys.path.insert(0, '/engine/tools/base')
from lib import *
import face, face_prior, face_fit as F, face_geo as G
services = boot()
out = sys.argv[-1]
style = os.environ.get('STYLE', 'anime')
h = make_human(services)
M = G.Model(h); n = M.n
prior, safe = face_prior.prior_for(style, '', {})
P_start = M.position(); lm, info = G.find_landmarks(M, P_start)
V = F.variables(prior, {}, F.fields(P_start, info))
jac = F.jacobian(V, n)
x0 = np.array([v.prior for v in V])
P0 = P_start + sum((x0[k] * jac[k] for k in range(len(V))), np.zeros((n, 3)))
lm0, info0 = G.find_landmarks(M, P0)
ez = info0['ez']
region = M.body & (P0[:, 2] > ez - 0.13) & (np.abs(P0[:, 0]) < 0.1) & (P0[:, 2] < ez + 0.13)
tris = []
for p in M.skin_polys:
    if all(region[i] for i in p):
        tris.append((p[0], p[1], p[2]))
        if len(p) == 4: tris.append((p[0], p[2], p[3]))
tris = np.array(tris)
edges = set()
for t in tris:
    for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])): edges.add((min(a, b), max(a, b)))
edges = np.array(sorted(edges))
def normals(P): 
    a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    nrm = np.cross(b - a, c - a); return nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12)
def elen(P): return np.linalg.norm(P[edges[:, 0]] - P[edges[:, 1]], axis=1)
N0, L0 = normals(P0), elen(P0)
Es = {s: G.eye_center(M, P0, s) for s in 'lr'}
ball = {s: M.group_ids[f'helper-{s}-eye'] for s in 'lr'}
def intrude(P):
    worst = 0.0
    for s in 'lr':
        E = P[ball[s]].mean(0); R = np.linalg.norm(P[ball[s]] - E, axis=1).mean()
        near = np.where(M.body & (np.linalg.norm(P - E, axis=1) < R * 1.4) & (P[:, 1] < E[1] + 0.002))[0]
        # skin vertices that sit inside the asset's ball (0.8 of the helper radius: the asset eye is smaller than its helper)
        d = np.linalg.norm(P[near] - E, axis=1) - R * 0.8
        worst = max(worst, float(-d.min()) if len(d) else 0.0)
    return worst
def flags(P):
    f = {}
    N = normals(P); f['folded'] = int(((N * N0).sum(1) < 0.0).sum())
    L = elen(P); r = L / np.maximum(L0, 1e-6); f['crushed'] = int((r < 0.25).sum()); f['stretched'] = int((r > 3.2).sum())
    f['intrude_mm'] = round(intrude(P) * 1000, 2)
    return f
base_f = flags(P0)
print('BASE', base_f)
table = {}
grid = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
for k, v in enumerate(V):
    ok_to = 0.0; why = None
    for w in grid:
        if w < v.prior and v.prior > 0 and w < 0.0: continue
        P = P0 + (w - x0[k]) * jac[k]
        f = flags(P)
        bad = f['folded'] > base_f['folded'] + 2 or f['crushed'] > base_f['crushed'] + 6 or f['stretched'] > base_f['stretched'] + 6 or f['intrude_mm'] > base_f['intrude_mm'] + 0.8
        if bad: why = f; break
        ok_to = w
    table[v.name] = {'safe': ok_to, 'prior': float(v.prior), 'first_bad': why}
json.dump({'base': base_f, 'table': table}, open(out, 'w'), indent=1)
for k, v in table.items(): print('%-34s safe %.2f prior %.2f %s' % (k, v['safe'], v['prior'], v['first_bad'] or ''))
