# FrameCue

**Training-free video style transfer** · HKUST ARIN5201

Zhangxizi Qiu · Zicheng Tang · Jialiang Li · Minho Joh

[Interactive gallery](https://civane.github.io/FrameCue/) · [Method code](method/) · [Evaluation toolkit](https://github.com/0x0addc001/video-style-transfer-eval) · [Download code ZIP](https://github.com/civane/FrameCue/raw/refs/heads/main/docs/FrameCue_Method.zip) · [Project report](docs/FrameCue.pdf)

FrameCue uses sparse stylized keyframes and short motion prompts to guide a frozen Wan2.2-I2V-A14B model. It generates the frames between each pair of anchors, then joins the intervals without duplicating boundary frames.

## ReCo-Bench results

Left to right: **Source · EchoStyle · FrameCue**. Click an example for the synchronized MP4.

[![Dance — Ghibli](docs/media/3873059-Ghibli.jpg)](https://civane.github.io/FrameCue/media/3873059-Ghibli.mp4)
[![Deer — Ukiyo-e](docs/media/3195531-Ukiyo-e.jpg)](https://civane.github.io/FrameCue/media/3195531-Ukiyo-e.mp4)
[![Office — Watercolor](docs/media/3129424-Watercolor.jpg)](https://civane.github.io/FrameCue/media/3129424-Watercolor.mp4)

The [gallery](docs/media/) contains **36 comparisons** (3 scenes × 12 styles), encoded for the web at 16 fps. The report evaluates **60 pairs** (5 videos × 12 styles) on the original 41-frame, 1280 × 720 clips. We use selected EchoStyle frames as shared anchors for this comparison, without passing the intermediate frames to the generator. The DAVIS pilot examples in the source package are separate from this evaluation.

## Run the example

Check the ReCo dance plan and packaged anchors using Python without a GPU:

```sh
git clone https://github.com/civane/FrameCue.git
cd FrameCue/method
python generate.py --refs examples/reco41/refs --check
```

See the [generation instructions](method/README.md) for weights, CUDA dependencies and rendering. The code consumes saved plans; model checkpoints and a live MLLM service are not bundled.

## Resources

- [ReCo-Bench dataset](https://huggingface.co/datasets/HiDream-ai/ReCo-Bench) and EchoStyle reference outputs
- [Companion evaluation toolkit](https://github.com/0x0addc001/video-style-transfer-eval)
- [Wan license](method/wan/LICENSE) and [Wan2.2 notices](method/wan/modules/wan22/LICENSE.txt)
