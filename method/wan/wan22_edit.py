"""FlowDirector video editing on the frozen Wan2.2 I2V A14B experts."""
import json
from pathlib import Path

import torch
from tqdm import tqdm

from .configs.wan_i2v_A14B import i2v_A14B
from .edit_utils import aggregate_edit_flows, keyword_indices, keyword_mask, load_video_frames, soften_keyword_mask
from .modules.t5 import T5EncoderModel
from .modules.vae import WanVAE
from .modules.wan22.model import WanModel
from .utils.fm_solvers_unipc import FlowUniPCMultistepScheduler


class Wan22Components:
    def __init__(self, checkpoint_dir, device_id, *, preload_experts=True):
        self.stream_experts = not preload_experts
        self.checkpoint_dir = root = Path(checkpoint_dir)
        self.device = torch.device(f"cuda:{device_id}")
        self.config = i2v_A14B
        self.text_encoder = T5EncoderModel(
            text_len=self.config.text_len, dtype=self.config.t5_dtype,
            device=torch.device("cpu"), checkpoint_path=root / self.config.t5_checkpoint,
            tokenizer_path=str(root / self.config.t5_tokenizer),
        )
        self.vae = WanVAE(vae_pth=root / self.config.vae_checkpoint, device=self.device)
        self.experts = {}
        if not preload_experts:
            return
        for name in (self.config.high_noise_checkpoint, self.config.low_noise_checkpoint):
            model = WanModel.from_pretrained(str(root / name), torch_dtype=torch.float32,
                                             local_files_only=True, low_cpu_mem_usage=True)
            self.experts[name] = model.eval().requires_grad_(False)

    def load_expert(self, name):
        if not self.stream_experts:
            return self.experts[name].to(self.device)
        from accelerate import init_empty_weights
        from safetensors import safe_open

        directory = self.checkpoint_dir / name
        config = WanModel.load_config(directory)
        with init_empty_weights(include_buffers=False):
            model = WanModel.from_config(config)
        model.to_empty(device=self.device)
        tensors = model.state_dict()
        index = json.loads((directory / "diffusion_pytorch_model.safetensors.index.json").read_text())
        if set(tensors) != set(index["weight_map"]):
            raise ValueError(f"Checkpoint tensor names do not match the {name} expert")
        for shard in sorted(set(index["weight_map"].values())):
            with safe_open(directory / shard, framework="pt", device="cpu") as mapped:
                for key in mapped.keys():
                    if index["weight_map"].get(key) != shard:
                        raise ValueError(f"Unexpected {key} in {shard}")
                    target = tensors.pop(key)
                    value = mapped.get_tensor(key)
                    if value.shape != target.shape:
                        raise ValueError(f"Unexpected shape for {key}")
                    target.copy_(value)
        if tensors:
            raise ValueError(f"Missing tensors in {name}: {list(tensors)[:3]}")
        return model.eval().requires_grad_(False)

    def encode_source(self, source_video_path, size, frame_num, *, mask_value=0, first_frame_only=False, first_frame_path=None):
        source = load_video_frames(self.vae, self.device, str(source_video_path), size, frame_num,
                                   echo_resize=True, first_frame_only=first_frame_only, first_frame_path=first_frame_path)
        channels, frames, height, width = source.shape
        if frame_num < 1 or (frame_num - 1) % 4 or (channels, frames) != (16, 1 + (frame_num - 1) // 4):
            raise ValueError(f"Unexpected source latent shape: {tuple(source.shape)}")
        # EchoStyle short-clip condition, shared by both CFG branches of each trajectory.
        mask = source.new_full((4, frames, height, width), mask_value)
        if first_frame_only:
            mask.zero_()
            mask[:, 0] = 1
        condition = torch.cat([mask, source])
        _, ph, pw = self.config.patch_size
        model_inputs = {"seq_len": frames * (height // ph) * (width // pw), "y": [condition]}
        return source, model_inputs

    def encode_text(self, prompts):
        self.text_encoder.model.to(self.device)
        try:
            return self.text_encoder(prompts, self.device)
        finally:
            self.text_encoder.model.cpu()


class Wan22FlowDirector(Wan22Components):
    @torch.inference_mode()
    def edit(self, target, source_video_path, source_prompt, size, frame_num,
              shift, sampling_steps, nmax_step, n_avg, worse_avg, guide_scale,
              tar_guide_scale, omega, seed, n_prompt, *, target_words=None):
        # The 41-frame ReCo clip fits in one official 11-latent-frame window.
        if frame_num != 41 or not 1 <= nmax_step <= sampling_steps:
            raise ValueError("Expected a 41-frame clip and a valid active step count")
        source, model_inputs = self.encode_source(source_video_path, size, frame_num)
        if guide_scale == 1 and tar_guide_scale == 1:
            src_ctx, tar_ctx = self.encode_text([source_prompt, target])
            neg_ctx = None
        else:
            src_ctx, tar_ctx, neg_ctx = self.encode_text([source_prompt, target, n_prompt])

        indices = None
        if target_words:
            indices = keyword_indices(self.text_encoder.tokenizer.tokenizer, target, target_words)
            print(f"FlowDirector block 18 target words: {target_words!r} at {indices}", flush=True)

        scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=self.config.num_train_timesteps,
                                                shift=1, use_dynamic_shifting=False, solver_order=2)
        scheduler.set_timesteps(sampling_steps, device=self.device, shift=shift)
        steps = scheduler.timesteps[-nmax_step:].tolist()
        generator = torch.Generator(device=self.device).manual_seed(seed)
        edited = source.clone()
        active_name = None
        boundary = self.config.boundary * self.config.num_train_timesteps
        model = None
        try:
            for step, next_step in tqdm(zip(steps, steps[1:] + [0]), total=len(steps)):
                name = (self.config.high_noise_checkpoint if step >= boundary
                        else self.config.low_noise_checkpoint)
                if name != active_name:
                    if active_name is not None:
                        if not self.stream_experts:
                            model.cpu()
                        del model
                    print(f"Editing with {name} from timestep {step}", flush=True)
                    model = self.load_expert(name)
                    active_name = name
                timestep = torch.tensor([step], device=self.device)
                sigma = step / self.config.num_train_timesteps
                velocities = []
                masks = []

                def capture(q, k):
                    masks.append(keyword_mask(q, k, indices, source.shape[1:], self.config.patch_size))

                with torch.autocast(self.device.type, dtype=self.config.param_dtype,
                                    enabled=self.device.type == "cuda"):
                    for _ in range(n_avg):
                        noise = torch.randn(source.shape, device=self.device, dtype=source.dtype,
                                            generator=generator)
                        noisy_source = (1 - sigma) * source + sigma * noise
                        noisy_target = edited + noisy_source - source
                        src_velocity = self.guided_velocity(model, noisy_source, timestep, src_ctx,
                                                            neg_ctx, guide_scale, model_inputs)
                        tar_velocity = self.guided_velocity(model, noisy_target, timestep, tar_ctx,
                                                            neg_ctx, tar_guide_scale, model_inputs,
                                                            capture if indices is not None else None)
                        velocities.append(tar_velocity - src_velocity)
                direction = aggregate_edit_flows(velocities, worse_avg, omega)
                if indices is not None:
                    if len(masks) != n_avg:
                        raise RuntimeError("Missing FlowDirector target attention maps")
                    spatial_weight = soften_keyword_mask(torch.stack(masks).any(dim=0))
                    if step == steps[0]:
                        print(f"First-step mean edit mask: {spatial_weight.mean().item():.3f}", flush=True)
                    direction = direction * spatial_weight
                edited = edited + ((next_step - step) / self.config.num_train_timesteps) * direction
        finally:
            if active_name is not None and not self.stream_experts:
                self.experts[active_name].cpu()
        del model
        return self.vae.decode([edited])[0]

    @staticmethod
    def guided_velocity(model, latent, timestep, context, negative, scale, model_inputs, capture=None):
        if capture is not None:
            attention = model.blocks[18].cross_attn
            attention.capture_keywords = capture
        try:
            positive = model([latent], t=timestep, context=[context], **model_inputs)[0]
        finally:
            if capture is not None:
                del attention.capture_keywords
        if scale == 1:
            return positive
        baseline = model([latent], t=timestep, context=[negative], **model_inputs)[0]
        return baseline + scale * (positive - baseline)
