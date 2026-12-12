# FrameCue | ARIN5201 — Method source

This archive contains the endpoint-conditioned Wan implementation, offline planning
examples, and sample inputs. It is a source snapshot, not the full benchmark.
Run the commands below from the extracted `FrameCue_Method/` directory.

## Check the packaged inputs without a GPU

```bash
python generate.py --refs examples/reco41/refs --check
python examples/pilot81/run_endpoint.py --check fig2 MLLM-Direct-5
```

The first command uses only Python's standard library. The second needs NumPy
and Pillow. It verifies the 81-frame plans, image dimensions and anchor hashes.

## Run with Wan2.2-I2V-A14B

Use Linux with a CUDA GPU, compatible PyTorch, torchvision, FlashAttention,
FFmpeg (libx264) and ffprobe. Install the remaining dependencies with
`python -m pip install -r requirements.txt`. Obtain the native weights with
`python download_weights.py` if needed. The large weights are not bundled.

### 41-frame ReCo example (1280 × 720, 16 fps)

```bash
python generate.py --refs examples/reco41/refs --checkpoint weights/Wan2.2-I2V-A14B --output outputs/dance.mp4
```

The default plan in `plans/dance_ghibli_41f_reproduction.json` takes five
EchoStyle reference images. It uses a fixed schedule, including one backward
interval with an orientation cue. Playback order is restored before stitching.
To use another video, pass a JSON file with the same schema via `--plan` and
its matching PNGs via `--refs`. The generator does not read the original video.
Style strings for the default plan are in `prompts/styles.json`.

### 81-frame dance pilots (832 × 480, 16 fps)

The archived plans use the original server checkpoint path. **Before rendering**,
set `spec.model` in the chosen example's `plan.json` to your local absolute
checkpoint directory. Pass the case name explicitly:

```bash
python examples/pilot81/run_endpoint.py --repo . fig2
python examples/pilot81/run_endpoint.py --repo . MLLM-Direct-5
```

Outputs go to `examples/pilot81/<case>/renders/<plan-hash>/video.mp4`.
The Figure 2 example uses frames 0, 20, 36, 56, 80. The separate MLLM-Direct-5
example uses 0, 20, 32, 52, 80. Each plan contains the full per-interval prompts.
Do not mix the two sets of reference frames.

## Implementation map

- Planning: the external MLLM step is offline. See `MLLM-Direct-5/mllm_selection.json`
  under `examples/pilot81/`, the two interval plans and `pilot5/README.md`.
  The latter documents a separate DAVIS selection study, including DP as a
  comparison only. No live MLLM API client is included.
- Appearance: provide stylized endpoints from an external stylizer. The optional
  `style_f0_editor.py` is an image-editing pilot, not required for the packaged anchors.
- Generation: `endpoint.py` encodes the sparse visual conditions; `wan/` supplies
  the frozen generator. See `wan/LICENSE` and `wan/modules/wan22/LICENSE.txt`.
- Assembly: `stitch.py` handles 720p joining and encoding. The 480p pilot runner
  uses its own join function. Both drop duplicate boundary frames and fade a
  spatial luminance correction over the next frames.

The examples cover selected runs, not all 60 pairs. No evaluation videos,
credentials, model weights or evaluation toolkit are included.
