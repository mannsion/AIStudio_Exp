"""SkinTokens inference with an explicitly verified native skeleton prefix."""
import numpy as np

from soma import MIXAMO, MIXAMO_PARENTS, bone_key


def predict(bundle, source, generate_kwargs):
    """Predict body-only skin, preserving the token-to-native channel contract."""
    import torch
    from skintokens import infer
    from skintokens.vendor.model.spec import ModelInput
    from skintokens.vendor.tokenizer.spec import TokenizeInput
    from skintokens.vendor.tokenizer.tokenizer_part import discretize, undiscretize

    asset = infer.build_asset(source.vertices, source.faces, normals=source.normals, cls='articulation')
    asset.matrix_local = np.tile(np.eye(4, dtype=np.float32), (52, 1, 1))
    asset.matrix_local[:, :3, 3] = source.joints
    asset.parents = source.parents.copy()
    asset.joint_names = list(source.joint_names)
    asset.skin = None  # The checkpoint's trim transform must not prune joints.
    original_faces = np.asarray(asset.faces).copy()
    infer.prepare_asset(bundle, asset)
    names = list(asset.joint_names or [])
    if len(names) != 52 or len(set(names)) != 52 or set(names) != set(source.joint_names):
        raise ValueError('SkinTokens preparation changed the 52 authored joints')
    keys = [bone_key(name) for name in names]
    parents = np.asarray(asset.parents, dtype=np.int64)
    if parents.shape != (52,) or any(parent >= index for index, parent in enumerate(parents) if parent >= 0):
        raise ValueError('Prepared skeleton is not parent-first')
    for index, parent in enumerate(parents):
        expected = MIXAMO_PARENTS[keys[index]]
        if (None if parent < 0 else keys[parent]) != expected:
            raise ValueError(f'Prepared skeleton changed the parent of {keys[index]}')
    if set(keys) != set(MIXAMO) or len(asset.vertices) != len(source.vertices) or not np.array_equal(asset.faces, original_faces):
        raise ValueError('SkinTokens preparation changed body topology or skeleton identity')
    if asset.joints is None or not np.isfinite(asset.joints).all():
        raise ValueError('Prepared skeleton contains non-finite joints')
    tokenizer = bundle.tokenizer
    low, high = tokenizer.continuous_range
    if not np.isfinite((low, high)).all() or high <= low or tokenizer.num_discrete < 2:
        raise ValueError('SkinTokens tokenizer has an invalid coordinate range')
    source_points = np.asarray(source.vertices, dtype=np.float64)
    source_joints = np.asarray(source.joints, dtype=np.float64)
    lower = np.minimum(source_points.min(axis=0), source_joints.min(axis=0))
    upper = np.maximum(source_points.max(axis=0), source_joints.max(axis=0))
    scale = float(np.max((upper - lower) / (high - low)))
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError('Authored body cannot be normalized for SkinTokens')
    center = (lower + upper) / 2
    bias = (low + high) / 2
    expected_vertices = (source_points - center) / scale + bias
    expected_joints = (source_joints[[source.joint_names.index(name) for name in names]] - center) / scale + bias
    if not np.allclose(asset.vertices, expected_vertices, rtol=0, atol=2e-6) or not np.allclose(asset.joints, expected_joints, rtol=0, atol=2e-6):
        raise ValueError('SkinTokens preparation changed vertex order or applied an unexpected transform')
    if np.any(asset.joints < low - 1e-6) or np.any(asset.joints > high + 1e-6):
        raise ValueError('Prepared skeleton exceeds the tokenizer range')
    tokens = tokenizer.tokenize(input=TokenizeInput(joints=asset.joints, parents=parents, cls=asset.cls, joint_names=names))
    decoded = tokenizer.detokenize(ids=tokens)
    expected = undiscretize(discretize(asset.joints, tokenizer.continuous_range, tokenizer.num_discrete),
                            tokenizer.continuous_range, tokenizer.num_discrete)
    if decoded.joints.shape != (52, 3) or not np.array_equal(decoded.parents, parents) or not np.array_equal(decoded.joints, expected):
        raise ValueError('Quantized skeleton does not retain exact channel order and parent topology')
    bin_width = float(high - low) / tokenizer.num_discrete
    if np.max(np.abs(decoded.joints - asset.joints)) > 1.5 * bin_width + 1e-6:
        raise ValueError('Quantized joints exceed the tokenizer error bound')
    if asset.sampled_vertices is None or asset.sampled_normals is None:
        raise ValueError('SkinTokens preparation did not sample the body surface')
    sampled_vertices = np.asarray(asset.sampled_vertices)
    sampled_normals = np.asarray(asset.sampled_normals)
    if sampled_vertices.ndim != 2 or sampled_vertices.shape[1] != 3 or not len(sampled_vertices) or sampled_normals.shape != sampled_vertices.shape or not np.isfinite(sampled_vertices).all() or not np.isfinite(sampled_normals).all():
        raise ValueError('SkinTokens sampled invalid body points or normals')
    vertices = torch.from_numpy(sampled_vertices).float().to(bundle.device)
    normals = torch.from_numpy(sampled_normals).float().to(bundle.device)
    generation = dict(infer.DEFAULT_GENERATE_KWARGS)
    generation.update(generate_kwargs)
    batch = {'vertices': vertices, 'normals': normals, 'cls': [asset.cls],
             'model_input': [ModelInput(asset=asset)], 'generate_kwargs': generation}
    with torch.no_grad():
        results = bundle.model.predict_step(batch, make_asset=True, skeleton_tokens=[tokens])['results']
    if len(results) != 1:
        raise ValueError('SkinTokens did not return exactly one prediction')
    result = results[0]
    def cpu_array(value):
        return np.asarray(value.detach().cpu().numpy() if hasattr(value, 'detach') else value)
    if not np.array_equal(cpu_array(result.input_ids), tokens) or not np.array_equal(cpu_array(result.output_ids)[:len(tokens)], tokens):
        raise ValueError('SkinTokens changed the supplied skeleton token prefix')
    output = result.detokenize_output
    if output is None or output.joints.shape != (52, 3) or not np.array_equal(output.parents, parents) or not np.array_equal(output.joints, decoded.joints):
        raise ValueError('SkinTokens decoded a different skeleton or channel sequence')
    predicted = result.asset
    if predicted is None or not np.array_equal(predicted.faces, asset.faces) or not np.array_equal(predicted.vertices, asset.vertices):
        raise ValueError('SkinTokens prediction changed body vertex or face ordering')
    if predicted.skin is None:
        raise ValueError('SkinTokens returned no body skin weights')
    dense = np.asarray(predicted.skin)
    if dense.shape != (len(source.vertices), 52) or not np.isfinite(dense).all() or np.any(dense < 0):
        raise ValueError('SkinTokens returned invalid body skin weights')
    return dense, names, {'tokenParentMismatches': 0, 'tokenChannels': len(names), 'tokenBinWidth': bin_width,
                          'maxNormalizedJointQuantization': float(np.linalg.norm(decoded.joints - asset.joints, axis=1).max())}
