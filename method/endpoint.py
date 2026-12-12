"""Sparse endpoint image conditioning and memory-mapped T5 loading from the dance runs."""
import numpy as np
from PIL import Image
import torch
from wan.echostyle import Wan22PromptVideo
from wan.modules.t5 import T5EncoderModel, umt5_xxl, HuggingfaceTokenizer


class EndpointVideo(Wan22PromptVideo):
    reference_dir = None
    endpoint_source = "independent"
    reference_frames = ()
    reference_regions = None  # Optional boolean masks on the DiT spatial token grid.

    def encode_source(self, source_video_path, size, frame_num, *, mask_value=0, first_frame_only=False):
        assert frame_num > 0 and frame_num % 4 == 1
        pixels = torch.zeros((3, frame_num, size[1], size[0]), device=self.device)
        known = pixels.new_zeros(frame_num)
        for i in self.reference_frames:
            with Image.open(self.reference_dir / f"{self.endpoint_source}_f{i:02}.png") as image:
                rgb = np.array(image.convert("RGB").resize(size, Image.Resampling.LANCZOS))
            pixels[:, i] = torch.from_numpy(rgb).permute(2, 0, 1).to(self.device).float() / 127.5 - 1
            if self.reference_regions is not None:
                region = torch.as_tensor(self.reference_regions[i], device=self.device)
                pixels[:, i] *= region.repeat_interleave(size[1] // region.shape[0], 0).repeat_interleave(size[0] // region.shape[1], 1)
            known[i] = 1
        encoded = self.vae.video_encode(pixels)
        _, frames, height, width = encoded.shape
        phase_masks = torch.cat((known[:1].repeat(3), known)).reshape(frames, 4).T
        mask = phase_masks[:, :, None, None].expand(-1, -1, height, width)
        if self.reference_regions is not None:
            mask = mask.clone()
            for i, region in self.reference_regions.items():
                region = torch.as_tensor(region, device=self.device)
                spatial = region.repeat_interleave(height // region.shape[0], 0).repeat_interleave(width // region.shape[1], 1)
                if i == 0:
                    mask[:, 0] *= spatial
                else:
                    mask[(i-1) % 4, (i+3)//4] *= spatial
        condition = torch.cat([mask, encoded])
        _, ph, pw = self.config.patch_size
        return encoded, dict(seq_len=frames * (height // ph) * (width // pw), y=[condition])


class MappedT5(T5EncoderModel):
    def __init__(self, *, text_len, dtype, device, checkpoint_path, tokenizer_path):
        self.text_len = text_len
        self.device = torch.device('cuda', torch.cuda.current_device())
        self.dtype = dtype
        self.model = umt5_xxl(encoder_only=True, return_tokenizer=False, dtype=dtype, device='meta')
        state = torch.load(checkpoint_path, map_location='cpu', weights_only=True, mmap=True)
        self.model.load_state_dict(state, strict=True, assign=True)
        del state
        self.model.to(device=self.device, dtype=dtype).eval().requires_grad_(False)
        self.tokenizer = HuggingfaceTokenizer(name=tokenizer_path, seq_len=text_len, clean='whitespace')
        print('Loaded T5 from memory-mapped weights',flush=True)


def encode_text_once(pipe, prompts):
    try:
        return pipe.text_encoder(prompts, pipe.device)
    finally:
        del pipe.text_encoder.model
        torch.cuda.empty_cache()
