"""The grow engine (`docs/grow.md`): a generated sculpt becomes a character with a clean skin, a skeleton inside it, flesh, paint,
eyes and a rig. Appearance is generated; structure is solved.

`carrier` is the only module that knows the carrier (NAVER's Anny); `meshio` reads and writes meshes; `look` draws contact sheets
on the CPU; `cli` runs an op on a folder. The ops are `anatomy/ops/grow_<stage>.py`.
"""
