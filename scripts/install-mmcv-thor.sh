#!/usr/bin/env bash
# Install the MMCV-backed BEVFusion model for Jetson Thor.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
venv="$root/.venv"
python="$venv/bin/python"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$venv/bin:$CUDA_HOME/bin:$PATH"
export PYTHONNOUSERSITE=1 PIP_REQUIRE_VIRTUALENV=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export TORCH_CUDA_ARCH_LIST=11.0 MMCV_WITH_OPS=1 FORCE_CUDA=1
export MAX_JOBS="${MAX_JOBS:-12}"
export CXXFLAGS="-g0 -O2"
export CPATH="$CUDA_HOME/include/cccl${CPATH:+:$CPATH}"

"$python" - <<'PY'
import sys
import torch

if sys.version_info[:2] != (3, 12) or torch.__version__ != "2.16.0+cu132":
    sys.exit("This build targets Python 3.12 and PyTorch 2.16.0+cu132.")
if torch.cuda.get_device_capability() != (11, 0):
    sys.exit("Expected a Thor GPU with compute capability 11.0.")
PY
if ! nvcc --version | grep -F 'release 13.2,'; then
    echo "Set CUDA_HOME to the CUDA 13.2 toolkit." >&2
    exit 1
fi

work="$venv/mmcv-thor"
mkdir -p "$work/tmp"
export TMPDIR="$work/tmp"
cd "$work"
# OpenDataLab 0.0.10 pulls in OpenXLab, which pins setuptools 60 on Python 3.12.
"$python" -m pip install --no-cache-dir \
    openmim==0.3.9 opendatalab==0.0.9 setuptools==80.10.2 \
    requests==2.34.2 rich==13.9.4 pandas==2.3.3 numpy==1.26.4 \
    ninja==1.13.0 wheel==0.45.1
# An earlier unpinned OpenMIM install can leave OpenXLab behind.
if "$python" -m pip show openxlab 2>/dev/null | grep -E '^Required-by:[[:space:]]*$' >/dev/null; then
    "$python" -m pip uninstall -y openxlab
fi
"$venv/bin/mim" install --no-cache-dir mmengine==0.10.7

archive=mmcv-2.1.0.tar.gz
if [[ ! -f "$archive" ]]; then
    curl -fLsS --retry 3 -o "$archive.part" \
        "https://files.pythonhosted.org/packages/a7/19/f97f0fd4d432113a232e75f965335be6b7bb6557ae9faf8051e9a012cadd/$archive"
    mv "$archive.part" "$archive"
fi
echo "d387bcab66b467479b6660310e23746cfc79c6e57acf04094680adb499a5cd3f  $archive" | sha256sum -c -
tar -xzf "$archive"
cd mmcv-2.1.0
# PyTorch 2.16 requires C++20 for both host and CUDA compilation.
sed -i 's/-std=c++17/-std=c++20/g' setup.py

"$python" -m pip wheel -v --no-cache-dir --no-deps --no-build-isolation \
    --wheel-dir "$work" . 2>&1 | tee "$work/build.log"
# Leave the unpacked source tree so its egg-info cannot mask the installed wheel.
cd "$root"
# Give MIM the C++20 wheel explicitly so it uses the Thor build.
"$venv/bin/mim" install --no-cache-dir \
    "$work/mmcv-2.1.0-cp312-cp312-linux_aarch64.whl" mmdet==3.2.0
"$python" -m pip check
"$python" - <<'PY'
import sys
from pathlib import Path

import torch
import mmcv
import mmcv._ext
from mmcv.ops import SparseConvTensor, SubMConv3d, get_compiling_cuda_version

assert mmcv.__version__ == "2.1.0"
assert Path(mmcv._ext.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert get_compiling_cuda_version() == torch.version.cuda
# Two adjacent active voxels exercise both the center and neighbor kernels.
features = torch.ones((2, 8), device="cuda")
indices = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 2]], dtype=torch.int32, device="cuda")
x = SparseConvTensor(features, indices, [3, 3, 3], 1)
layer = SubMConv3d(8, 8, 3, padding=1, bias=False).cuda().eval()
with torch.no_grad():
    layer.weight.fill_(1)
    result = layer(x).features
    torch.testing.assert_close(result, torch.full_like(features, 16))
print("MMCV", mmcv.__version__, "CUDA", get_compiling_cuda_version(), "sparse convolution passed")
PY

repo="$root/mmdetection3d"
if [[ ! -d "$repo" ]]; then
    git clone --depth 1 --branch v1.4.0 https://github.com/open-mmlab/mmdetection3d.git "$repo"
fi
if [[ "$(git -C "$repo" rev-parse HEAD)" != fe25f7a51d36e3702f961e198894580d83c4387b ]]; then
    echo "Expected MMDetection3D v1.4.0 at $repo." >&2
    exit 1
fi

# The config imports projects.BEVFusion, so expose the whole checkout to Python.
"$python" -m pip install --no-cache-dir --no-build-isolation --use-pep517 \
    --config-settings editable_mode=compat -e "$repo" \
    numpy==1.26.4 "opencv-python<4.12" "opencv-python-headless<4.12"
"$python" -m pip check

cd "$repo"
# Let PyTorch choose the Thor target from TORCH_CUDA_ARCH_LIST.
sed '/-gencode=arch=compute_/d' projects/BEVFusion/setup.py > "$work/setup_bevfusion.py"
"$python" "$work/setup_bevfusion.py" build_ext --inplace --build-temp "$work/ops-temp" \
    --build-lib "$work/ops-lib" 2>&1 | tee "$work/bevfusion-build.log"

cd "$root"
"$python" - <<'PY'
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from mmdet3d.models.layers.spconv import IS_SPCONV2_AVAILABLE
from world_model.models.bevfusion import BEVFusion, CHECKPOINT, MODEL_NAME, load_checkpoint_weights

if IS_SPCONV2_AVAILABLE:
    sys.exit("This installer uses MMCV sparse kernels. Use a project .venv without external spconv.")

if CHECKPOINT.exists():
    model = BEVFusion()
else:
    filename = f"{MODEL_NAME}-5239b1af.pth"
    url = f"https://download.openmmlab.com/mmdetection3d/v1.1.0_models/bevfusion/{filename}"
    digest = "e68c6c084d8971f4f879751b0ed3981f575c24ee3cf385a1e39197c26a9bb3ab"
    CHECKPOINT.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=CHECKPOINT.parent) as staging:
        source = Path(staging) / filename
        subprocess.run(["curl", "-fLsS", "--retry", "3", "-o", source, url], check=True)
        with source.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                sys.exit(f"Checkpoint checksum mismatch for {filename}")

        weights = load_checkpoint_weights(source)
        # spconv 2 stores output channels first. MMCV expects them last.
        for name, tensor in weights.items():
            if name.startswith("pts_middle_encoder.") and tensor.ndim == 5:
                weights[name] = tensor.movedim(0, -1).contiguous()

        # Load strictly before publishing a new checkpoint for the viewer.
        converted = Path(staging) / CHECKPOINT.name
        torch.save({"state_dict": weights}, converted)
        model = BEVFusion(converted)
        converted.replace(CHECKPOINT)

print(f"Loaded BEVFusion on {next(model.model.parameters()).device} from {CHECKPOINT}")
if Path("data/nuscenes/v1.0-mini/sample.json").is_file():
    from world_model.adapters import load_nuscenes_dataset, read_sensor_frame

    frame = read_sensor_frame(load_nuscenes_dataset(), "scene-0061", 0)
    scene = model.predict(frame)
    assert scene.frame_id == frame.frame_id and scene.boxes
    print(f"nuScenes Mini scene-0061 frame 0: {len(scene.boxes)} boxes")
PY
