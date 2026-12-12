"""EchoStyle's standard short-clip sampler on the shared native Wan2.2 experts."""
from contextlib import nullcontext
import time
import torch
from tqdm import tqdm

from .edit_utils import keyword_indices
from .wan22_edit import Wan22Components
from .utils.fm_solvers_unipc import FlowUniPCMultistepScheduler


@torch.no_grad()
def merge_adapter(model, path):
    # The released PEFT checkpoints use rank 64 and alpha 32 for every linear layer.
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    for name, layer in model.named_modules():
        if not isinstance(layer, torch.nn.Linear):
            continue
        prefix = f"base_model.model.{name}"
        a = state.pop(f"{prefix}.lora_A.default.weight")
        b = state.pop(f"{prefix}.lora_B.default.weight")
        if a.shape != (64, layer.in_features) or b.shape != (layer.out_features, 64):
            raise ValueError(f"Unexpected adapter dimensions for {name} in {path}")
        layer.weight.addmm_(b.to(layer.weight), a.to(layer.weight), alpha=32 / 64)
    if state:
        raise ValueError(f"Unexpected EchoStyle adapter keys in {path}: {list(state)[:5]}")


class Wan22PromptVideo(Wan22Components):
    @torch.inference_mode()
    def generate(self, target, source_video_path, size, frame_num, seed, *, mask_value=0, double_attention_phrase=None, first_frame_only=False, motion_source=None,
                 init_video=None, init_sigma=0.72, trace=None, grayscale_init=False, zero_source_init=False,
                 correct_velocity=None, transform_initial_source=None, flow_guidance=None, image_reference=None, first_frame_path=None,
                 reuse_text=False, timings=None):
        anchor_args = {} if first_frame_path is None else {"first_frame_path": first_frame_path}
        source, model_inputs = self.encode_source(source_video_path, size, frame_num, mask_value=mask_value,
                                                     first_frame_only=first_frame_only, **anchor_args)
        prompts = (target, self.config.sample_neg_prompt)
        if reuse_text:
            if getattr(self, "_cached_prompts", None) != prompts:
                self._cached_text = self.encode_text(list(prompts))
                self._cached_prompts = prompts
            condition, negative = self._cached_text
        else:
            condition, negative = self.encode_text(list(prompts))
        if motion_source is not None:
            if not first_frame_only:
                raise ValueError("The motion control requires a stylized first frame")
            from .motion_guide import guide_velocity, motion_reference
            reference = motion_reference(self.vae, self.device, motion_source, source_video_path, size, frame_num)
            if reference.shape != source.shape:
                raise ValueError(f"Unexpected motion reference shape: {reference.shape}")
        positive_inputs = dict(model_inputs)
        if double_attention_phrase:
            tokenizer = self.text_encoder.tokenizer.tokenizer
            indices = keyword_indices(tokenizer, target, double_attention_phrase)
            if max(indices) >= condition.shape[0]:
                raise ValueError("Style phrase is outside the encoded text")
            positive_inputs["double_attention_tokens"] = torch.tensor(indices, device=self.device)
            print(f"Positive attention x2 for {double_attention_phrase!r}, token indices {indices}", flush=True)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        latent = torch.randn(source.shape, device=self.device, dtype=torch.float32, generator=generator)
        if image_reference is not None:
            if flow_guidance is not None:
                raise ValueError("Sparse flow indices address the video-only grid")
            clean_ref, ref_position = image_reference
            if not 0 <= ref_position < source.shape[1] or clean_ref.shape != source[:, :1].shape:
                raise ValueError("Reference latent does not match the clip")
            ref_noise = latent[:, ref_position:ref_position+1].clone()
            ref_condition = torch.cat((clean_ref.new_ones(4, *clean_ref.shape[1:]), clean_ref))
        scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=self.config.num_train_timesteps,
                                                shift=1, use_dynamic_shifting=False)
        scheduler.set_timesteps(self.config.sample_steps, device=self.device, shift=self.config.sample_shift)
        start = 0
        if init_video is not None:
            if not first_frame_only or motion_source is not None or not 0 < init_sigma < 1:
                raise ValueError("Video initialization needs a first-frame condition, a sigma in (0,1), and no flow guide")
            from .edit_utils import load_video_frames
            original = load_video_frames(self.vae, self.device, str(init_video), size, frame_num,
                                         echo_resize=True, grayscale=grayscale_init)
            if transform_initial_source is not None:
                original = transform_initial_source(original)
            if zero_source_init:
                original = torch.zeros_like(original)
                print(f"Zero source latent; sampling shape (C,T,H,W)={tuple(original.shape)}", flush=True)
            start = int((scheduler.sigmas[:-1] - init_sigma).abs().argmin())
            scheduler.set_begin_index(start)
            latent = scheduler.add_noise(original.unsqueeze(0), latent.unsqueeze(0),
                                         scheduler.timesteps[start:start + 1]).squeeze(0)
            print(f"Video initialization: sigma={scheduler.sigmas[start].item():.4f}, "
                  f"{len(scheduler.timesteps) - start} denoising steps", flush=True)
        boundary = self.config.boundary * self.config.num_train_timesteps
        if timings is not None:
            torch.cuda.synchronize(self.device)
            loop_start = time.perf_counter()
            expert_seconds = 0.
        active_name = None
        try:
            for index, t in enumerate(tqdm(scheduler.timesteps[start:]), start=start):
                name = (self.config.high_noise_checkpoint if t.item() >= boundary
                        else self.config.low_noise_checkpoint)
                if active_name != name:
                    if timings is not None:
                        torch.cuda.synchronize(self.device)
                        switch_start = time.perf_counter()
                    if active_name is not None:
                        if not self.stream_experts:
                            model.cpu()
                        del model
                    model = self.load_expert(name)
                    active_name = name
                    if timings is not None:
                        torch.cuda.synchronize(self.device)
                        expert_seconds += time.perf_counter() - switch_start
                with torch.autocast(self.device.type, dtype=self.config.param_dtype,
                                    enabled=self.device.type == "cuda"):
                    step = t.reshape(1)
                    extra = {}
                    if image_reference is not None:
                        sigma = scheduler.sigmas[index].to(clean_ref)
                        ref_input = torch.cat((torch.lerp(clean_ref, ref_noise, sigma), ref_condition))
                        extra["image_reference"] = (ref_input, ref_position)
                    if trace is not None:
                        trace.before(index, model)
                    with (flow_guidance.at_step(model, index - start, len(scheduler.timesteps) - start)
                          if flow_guidance is not None else nullcontext()):
                        positive = model([latent], t=step, context=[condition], **positive_inputs, **extra)[0]
                        baseline = model([latent], t=step, context=[negative], **model_inputs, **extra)[0]
                    guided = baseline + 5.0 * (positive - baseline)
                    if trace is not None:
                        trace.after(index, model, latent, step, scheduler.sigmas[index].item(),
                                    condition, negative, model_inputs)
                if motion_source is not None:
                    fraction = index / len(scheduler.timesteps)
                    if fraction < 0.6:
                        strength = 0.8 * min(1.0, (0.6 - fraction) / 0.2)
                        guided = guide_velocity(guided.float(), latent, reference, scheduler.sigmas[index].item(), strength)
                if trace is not None:
                    trace.record(index, t, name, latent, guided, scheduler.sigmas[index].item())
                if correct_velocity is not None:
                    guided = correct_velocity(index - start + 1, float(scheduler.sigmas[index]), latent, guided)
                latent = scheduler.step(guided.unsqueeze(0), t, latent.unsqueeze(0),
                                        generator=generator, return_dict=False)[0].squeeze(0)
        finally:
            if active_name is not None and not self.stream_experts:
                self.experts[active_name].cpu()
        if timings is not None:
            torch.cuda.synchronize(self.device)
            timings["expert_switch_seconds"] = expert_seconds
            timings["denoise_seconds"] = time.perf_counter() - loop_start - expert_seconds
            timings["denoise_steps"] = len(scheduler.timesteps) - start
        del model
        return self.vae.decode([latent])[0]


class EchoStyle(Wan22PromptVideo):
    def __init__(self, checkpoint_dir, device_id, adapters, *, stream_experts=False):
        for path in adapters.values():
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}; run download_weights.py --echostyle")
        self.adapters = adapters
        super().__init__(checkpoint_dir, device_id, preload_experts=not stream_experts)
        for name, model in self.experts.items():
            merge_adapter(model, adapters[name])

    def load_expert(self, name):
        model = super().load_expert(name)
        if self.stream_experts:
            merge_adapter(model, self.adapters[name])
        return model
