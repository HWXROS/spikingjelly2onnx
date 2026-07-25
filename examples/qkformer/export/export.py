#!/usr/bin/env python3
"""
Export QKFormer (CIFAR-100, fp32, single-step, BN-fused) to ONNX/MLIR for FHCA.

Flow (follows the verified spikingformer template):
  1. Instantiate the single-step model (export/model.py).
  2. Load the official fp32 checkpoint with strict=True.
  3. Fuse all Conv+BN pairs with spiking_mlir.auto_fuse_bn and verify the
     fused model reproduces the original output (max diff < 1e-6).
  4. Export ONNX + MLIR via spiking_mlir.import_onnx_model (fuse_bn=False,
     BN already fused manually).
  5. Simplify the ONNX with onnxsim (eliminates dynamic shapes), then
     re-convert the simplified ONNX to MLIR.
  6. Single-step inference on CIFAR-100 test images 0..4 and compare the
     predictions with the verified reference [68, 33, 72, 51, 71].
"""

import os
import pickle
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from model import qkformer_cifar100_singlestep  # noqa: E402
from spiking_mlir import import_onnx_model, auto_fuse_bn  # noqa: E402
# NOTE: the model uses clock_driven MultiStepLIFNode, so reset_net must come
# from spikingjelly.clock_driven (the activation_based variant does not
# recognize clock_driven MemoryModules and silently skips the reset).
from spikingjelly.clock_driven import functional  # noqa: E402

CHECKPOINT = os.path.join(HERE, '../weights/qk.pth.tar')
OUTPUT_DIR = os.path.join(HERE, 'result')
ONNX_PATH = os.path.join(OUTPUT_DIR, 'qkformer_cifar100_fp32.onnx')
MLIR_PATH = os.path.join(OUTPUT_DIR, 'qkformer_cifar100_fp32.mlir')

CIFAR100_TEST = ('/home/hwx/HCA/FPGA-SNN/FastHCA/gen-mlir2hls/'
                 'cifar100_int8_all/output/data/cifar-100-python/test')
CIFAR100_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR100_STD = (0.2470, 0.2435, 0.2616)
REFERENCE_PREDS = [68, 33, 72, 51, 71]
NUM_IMAGES = 5


def onnx_to_mlir(onnx_path, mlir_path):
    """ONNX -> MLIR (Torch dialect), same path as spiking_mlir.import_onnx_model."""
    import onnx
    from onnx import shape_inference
    from torch_mlir.extras import onnx_importer
    from torch_mlir.dialects import torch as torch_d
    from torch_mlir.ir import Context

    model_proto = onnx.load(onnx_path)
    model_proto = shape_inference.infer_shapes(model_proto)
    context = Context()
    torch_d.register_dialect(context)
    config = onnx_importer.Config()
    model_info = onnx_importer.ModelInfo(model_proto, config=config)
    m = model_info.create_module(context=context).operation
    imp = onnx_importer.NodeImporter.define_function(model_info.main_graph, m)
    imp.import_all()
    with open(mlir_path, 'wt') as f:
        print(m.get_asm(), file=f)


def load_cifar100_images(num_images):
    with open(CIFAR100_TEST, 'rb') as f:
        d = pickle.load(f, encoding='bytes')
    data = d[b'data']       # (10000, 3072) uint8
    labels = d[b'fine_labels']
    mean = np.array(CIFAR100_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(CIFAR100_STD, dtype=np.float32).reshape(3, 1, 1)
    imgs = []
    for i in range(num_images):
        img = data[i].reshape(3, 32, 32).astype(np.float32) / 255.0
        img = (img - mean) / std
        imgs.append(torch.from_numpy(img))
    return imgs, labels[:num_images]


def export():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print('=' * 60)
    print('Exporting QKFormer CIFAR-100 (single-step, fp32, BN-fused)')
    print('=' * 60)

    # 1. Build single-step model
    model = qkformer_cifar100_singlestep()
    model.eval()
    print(f'Model: {type(model).__name__}')
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}')

    # 2. Load official checkpoint (strict)
    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    state = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    print(f'Checkpoint loaded (strict=True): {CHECKPOINT}')
    print(f'  epoch={ckpt.get("epoch", "N/A")}  metric={ckpt.get("metric", "N/A")}')

    # 3. Reference output before BN fusion
    dummy = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        functional.reset_net(model)
        out_orig = model(dummy)
    print(f'Forward test (orig): input={tuple(dummy.shape)} -> output={tuple(out_orig.shape)}')

    # 4. BN fusion + consistency check
    print('\nBN fusion (auto_fuse_bn)...')
    fused_model = auto_fuse_bn(model, inplace=False, verbose=True)
    fused_model.eval()
    with torch.no_grad():
        functional.reset_net(fused_model)
        out_fused = fused_model(dummy)
    max_diff = (out_orig - out_fused).abs().max().item()
    print(f'BN fusion max diff: {max_diff:.3e}')
    assert max_diff < 1e-6, f'BN fusion changed the output (max diff {max_diff})'

    # 5. CIFAR-100 test images 0..4, single-step inference.
    # NOTE: this must run BEFORE import_onnx_model(), because import_onnx_model
    # replaces every MultiStepLIFNode in-place with an export-only
    # LIFNodeWrapper whose CPU implementation is the identity function (see
    # spiking_mlir/register.py). Without the spiking nonlinearity the residual
    # activations overflow to inf/NaN, so the post-export module object is no
    # longer usable for inference.
    print('\n--- CIFAR-100 single-step inference (fused model) ---')
    imgs, labels = load_cifar100_images(NUM_IMAGES)
    preds = []
    with torch.no_grad():
        for i, img in enumerate(imgs):
            functional.reset_net(fused_model)
            out = fused_model(img.unsqueeze(0))
            pred = out.argmax(1).item()
            preds.append(pred)
            print(f'Image {i}: pred={pred}, true={labels[i]}, '
                  f'ref={REFERENCE_PREDS[i]} '
                  f'{"(match)" if pred == REFERENCE_PREDS[i] else "(MISMATCH vs ref)"}')
    print(f'\nPredictions: {preds}')
    print(f'Reference  : {REFERENCE_PREDS}')
    if preds == REFERENCE_PREDS:
        print('All predictions match the verified reference.')
    else:
        print('WARNING: predictions differ from the verified reference '
              '(single-step vs T=4 time-averaged inference may diverge).')

    # 6. Export ONNX + MLIR (BN already fused -> fuse_bn=False)
    print('\n' + '=' * 60)
    print('Exporting ONNX + MLIR via spiking_mlir...')
    print('=' * 60)
    import_onnx_model(
        model=fused_model,
        input_shape=(1, 3, 32, 32),
        output_path=ONNX_PATH,
        mlir_output_path=MLIR_PATH,
        fuse_bn=False,
    )

    # 7. Simplify ONNX (eliminate dynamic shapes), re-convert to MLIR
    print('\nSimplifying ONNX with onnxsim...')
    import onnx
    import onnxsim
    model_simp, check = onnxsim.simplify(ONNX_PATH)
    assert check, 'onnxsim.simplify check failed'
    onnx.save(model_simp, ONNX_PATH)
    print(f'Simplified ONNX saved: {ONNX_PATH}')
    onnx_to_mlir(ONNX_PATH, MLIR_PATH)
    print(f'MLIR re-exported from simplified ONNX: {MLIR_PATH}')

    # 8. Stats
    proto = onnx.load(ONNX_PATH)
    num_nodes = len(proto.graph.node)
    num_initializers = len(proto.graph.initializer)
    with open(MLIR_PATH) as f:
        mlir_lines = sum(1 for _ in f)
    onnx_size = os.path.getsize(ONNX_PATH)
    print('\n--- Export stats ---')
    print(f'ONNX nodes: {num_nodes}')
    print(f'ONNX initializers: {num_initializers}')
    print(f'ONNX size: {onnx_size / 1024 / 1024:.2f} MB')
    print(f'MLIR lines: {mlir_lines}')
    bn_nodes = [n for n in proto.graph.node if n.op_type == 'BatchNormalization']
    print(f'Remaining BatchNormalization nodes: {len(bn_nodes)}')

    print('\nExport successful!')
    print(f'  ONNX: {ONNX_PATH}')
    print(f'  MLIR: {MLIR_PATH}')
    return True


if __name__ == '__main__':
    export()
