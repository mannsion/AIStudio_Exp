"""The designed hands and feet (v2's outside-in surfaces, kept): `hand.py` and `foot.py` build one hand or foot as a signed
distance field lofted from the skeleton's own joints (design values in plans/human/skin/hand.json and foot.json) from
`loft.py` (stations of `contour.py` sections), `feature.py` (domes and grooves) and `form.py` (`sized`). `join.py` weights
them in across the wrists and ankles (`Ends`, `Lerp`, `Inset`): the body composes them into its inside-out skin
(anatomy/plan/body.py `Extremities`). `form.py` also keeps the skeleton's levels and heights the design solve and the inverse fit
read. The trunk, limbs, neck and head are not built here: they are the inner anatomy's outer boundary (docs/design.md §1, §6).
"""
