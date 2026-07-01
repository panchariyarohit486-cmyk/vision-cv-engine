"""Export MiDaS-small depth model to ONNX for offline on-device use.

Run once on your PC (needs internet only to download MiDaS weights + 'timm').
Produces midas_small.onnx (input 1x3x256x256), which runs via ONNX Runtime Mobile.

NOTE: dynamo=False forces the classic TorchScript exporter. The new dynamo exporter
(default in recent torch) can save an opset-18/IR-10 model that onnxruntime fails to load.
"""
import torch

midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
midas.eval()

dummy = torch.randn(1, 3, 256, 256)          # fixed input, RGB, ImageNet-normalized
torch.onnx.export(
    midas, dummy, "midas_small.onnx",
    input_names=["input"], output_names=["depth"],
    opset_version=17,
    dynamo=False,                            # classic exporter -> onnxruntime-friendly
)
print("Saved midas_small.onnx  (input 1x3x256x256, output relative inverse-depth).")