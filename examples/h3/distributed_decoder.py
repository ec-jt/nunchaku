"""Distribute independent stock H3 temporal decode chunks, preserving its blend.

Every rank holds the same calibrated decoder. Raw FP16 chunks move to rank zero,
where the unmodified upstream temporal blend/finalization writes the output.
CPU output is the default; CUDA output avoids host pixels for GPU video export.
No spatial/temporal tiles, frame overlaps or decoder weights are changed.
"""

import torch
import torch.distributed as dist


class DistributedH3Decoder:
    def __init__(self, vae, group=None):
        self.vae, self.group = vae, group
        self.rank = dist.get_rank(group) if dist.is_initialized() else 0
        self.world = dist.get_world_size(group) if dist.is_initialized() else 1
        self.network = vae.first_stage_model
        if self.network.noncausal or self.network.__class__.__name__ != "MiniMaxH3VideoVAE":
            raise ValueError("This dispatcher requires the stock causal H3 video decoder")
        self.last_record = {}

    @torch.inference_mode()
    def decode(self, latents, uint8=False, output_device="cpu"):
        model = self.network
        output_device = torch.device(output_device)
        z = latents.to(device=self.vae.device, dtype=self.vae.vae_dtype)
        if z.shape[2] == 1:
            if output_device.type != "cpu":
                raise ValueError("GPU-resident export currently requires a temporal video, not a single latent frame")
            if self.rank != 0:
                return None
            output = self.vae.decode(latents)
            return (output * 255).round().to(torch.uint8) if uint8 else output
        # Exactly the normalization and padding performed by stock decode().
        normalized = z * model.latents_std.view(1, -1, 1, 1, 1).to(z) + model.latents_mean.view(1, -1, 1, 1, 1).to(z)
        padding, count = model._decode_temporal_chunks(z.shape[2])
        if padding:
            normalized = torch.cat([normalized, normalized[:, :, -1:].repeat(1, 1, padding, 1, 1)], dim=2)
        chunk_size, overlap = model.tokens_chunk_size, model.token_overlap
        local = {}
        for index in range(self.rank, count, self.world):
            chunk = normalized[:, :, index * chunk_size : (index + 1) * chunk_size + overlap]
            local[index] = model._adaptive_decode(chunk).contiguous()
        chunks = []
        transferred = 0
        for index in range(count):
            owner = index % self.world
            if owner == self.rank:
                chunk = local.pop(index)
                if self.rank == 0:
                    chunks.append(chunk)
                else:
                    dist.send(chunk, dst=dist.get_global_rank(self.group, 0) if self.group else 0, group=self.group)
            elif self.rank == 0:
                length = min(chunk_size + overlap, normalized.shape[2] - index * chunk_size)
                chunk = torch.empty(
                    z.shape[0],
                    model.decoder.out_channels,
                    length * model.vae_ratio_t,
                    z.shape[-2] * model.vae_ratio,
                    z.shape[-1] * model.vae_ratio,
                    device=z.device,
                    dtype=z.dtype,
                )
                dist.recv(chunk, src=dist.get_global_rank(self.group, owner) if self.group else owner, group=self.group)
                transferred += chunk.numel() * chunk.element_size()
                chunks.append(chunk)
        self.last_record = dict(
            chunks=count, workers=self.world, received_raw_bytes=transferred, output_device=str(output_device)
        )
        if self.rank != 0:
            return None
        # Reuse the upstream overlap handling verbatim rather than maintaining
        # a second blend algorithm. This dispatcher is called serially per model.
        pending = iter(chunks)
        original = model._adaptive_decode
        original_finalize = model._finalize_pixels
        finite = torch.ones((), dtype=torch.bool, device=z.device)

        def finalize(part):
            pixels = original_finalize(part)
            finite.logical_and_(torch.isfinite(pixels).all())
            return (pixels * 255).round().to(torch.uint8)

        model._adaptive_decode = lambda *args, **kwargs: next(pending)
        if uint8:
            model._finalize_pixels = finalize
        try:
            output = torch.empty(
                model.decode_output_shape(z.shape), device=output_device, dtype=torch.uint8 if uint8 else torch.float32
            )
            model.decode(z, output_buffer=output)
            if next(pending, None) is not None:
                raise RuntimeError("Decoder did not consume all computed temporal chunks")
            if uint8 and not bool(finite):
                raise RuntimeError("Non-finite decoded pixels before byte conversion")
        finally:
            model._adaptive_decode = original
            model._finalize_pixels = original_finalize
        return output.movedim(1, -1)
