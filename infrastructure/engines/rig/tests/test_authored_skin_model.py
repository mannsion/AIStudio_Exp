"""CPU-only model-contract tests using synthetic weights and a fake predictor."""
import copy
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import torch

sys.path[:0] = ['/engine', '/opt/skintokens']
from authored_skin.model import predict
from soma import MIXAMO, MIXAMO_PARENTS
from skintokens.vendor.data.augment import AugmentAffine, AugmentNormalize, AugmentTrim
from skintokens.vendor.tokenizer.tokenizer_part import TokenizerPart
from skintokens.vendor.rig_package.info.asset import Asset


class FakeTransform:
    def __init__(self, reorder=False):
        self.reorder = reorder

    def apply(self, asset):
        AugmentTrim.parse().transform(asset)
        AugmentAffine.parse(normalize_into=[-1., 1.]).transform(asset)
        AugmentNormalize.parse().transform(asset)
        if self.reorder:
            asset.vertices[[0, 1]] = asset.vertices[[1, 0]]
        asset.sampled_vertices = asset.vertices.copy()
        asset.sampled_normals = asset.vertex_normals.copy()


class FakeModel:
    def __init__(self, tokenizer, wrong_prefix=False, wrong_parent=False):
        self.tokenizer = tokenizer
        self.wrong_prefix = wrong_prefix
        self.wrong_parent = wrong_parent

    def predict_step(self, batch, make_asset, skeleton_tokens):
        self.assertions = (make_asset, len(skeleton_tokens))
        tokens = skeleton_tokens[0].copy()
        decoded = self.tokenizer.detokenize(tokens)
        if self.wrong_parent:
            decoded.parents[-1] = 0
        output = tokens.copy()
        if self.wrong_prefix:
            output[1] += 1
        asset = batch['model_input'][0].asset
        skin = np.zeros((len(asset.sampled_vertices), 52), np.float32)
        skin[:, 0] = 1
        predicted = Asset.from_data(vertices=asset.vertices.copy(), faces=asset.faces.copy(),
                                    sampled_vertices=asset.sampled_vertices.copy(), sampled_skin=skin,
                                    joints=decoded.joints, parents=np.asarray(decoded.parents))
        return {'results': [SimpleNamespace(input_ids=torch.tensor(tokens), output_ids=torch.tensor(output), detokenize_output=decoded, asset=predicted)]}


class AuthoredSkinModelTests(unittest.TestCase):
    def setUp(self):
        keys = list(MIXAMO)
        self.names = ['mixamorig:' + key for key in keys]
        parents = np.array([-1 if MIXAMO_PARENTS[key] is None else keys.index(MIXAMO_PARENTS[key]) for key in keys])
        joints = np.array([[((i % 8) - 3.5) * .2, ((i // 8) - 3) * .2, ((i % 3) - 1) * .13] for i in range(52)], np.float32)
        vertices = np.array([[-1, -1, -1], [1, -1, 1], [-1, 1, 1], [1, 1, -1]], np.float32)
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int64)
        normals = np.tile([0., 0., 1.], (4, 1)).astype(np.float32)
        self.source = SimpleNamespace(vertices=vertices, faces=faces, normals=normals, joints=joints,
                                      parents=parents, joint_names=self.names)
        self.tokenizer = TokenizerPart.parse(num_discrete=256, continuous_range=[-1., 1.],
                                             cls_token_id={'rignet': 0, 'vroid': 1, 'articulation': 2},
                                             parts_token_id={'body': 0, 'hand': 1})

    def bundle(self, **kwargs):
        model = FakeModel(self.tokenizer, wrong_prefix=kwargs.get('wrong_prefix', False),
                          wrong_parent=kwargs.get('wrong_parent', False))
        return SimpleNamespace(transform=FakeTransform(kwargs.get('reorder', False)), tokenizer=self.tokenizer,
                               model=model, device='cpu')

    def test_exact_prefix_and_channel_order(self):
        dense, names, metrics = predict(self.bundle(), self.source, {})
        self.assertEqual(names, self.names)
        self.assertEqual(dense.shape, (4, 52))
        self.assertEqual(metrics['tokenParentMismatches'], 0)
        self.assertEqual(metrics['tokenChannels'], 52)
        self.assertGreater(metrics['maxNormalizedJointQuantization'], 0)

    def test_rejects_vertex_reorder_and_changed_output(self):
        with self.assertRaisesRegex(ValueError, 'vertex order'):
            predict(self.bundle(reorder=True), self.source, {})
        with self.assertRaisesRegex(ValueError, 'token prefix'):
            predict(self.bundle(wrong_prefix=True), self.source, {})
        with self.assertRaisesRegex(ValueError, 'different skeleton'):
            predict(self.bundle(wrong_parent=True), self.source, {})

    def test_rejects_quantized_parent_collision(self):
        source = copy.deepcopy(self.source)
        source.joints[5] = source.joints[3]
        with self.assertRaisesRegex(ValueError, 'parent topology'):
            predict(self.bundle(), source, {})


if __name__ == '__main__':
    unittest.main()
