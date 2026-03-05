# Car Engine Pet (ComfyUI Plugin)

Custom node pack for SDXL Turbo regional and step-window sampling experiments.

## Install

```bash
cd /path/to/ComfyUI/custom_nodes
git clone git@github.com:veighnsche/car-engine-pet-comfyui.git
```

Restart ComfyUI after changes.

## File Layout

- `__init__.py`: ComfyUI node registration (`NODE_CLASS_MAPPINGS` / display names)
- `nodes/cep_common.py`: shared sampling, sigma, mask, and latent helpers
- `nodes/cep_sampler.py`: generic sampler and step-range sampler nodes
- `nodes/cep_seed.py`: deterministic seed helper nodes
- `nodes/cep_turbo.py`: SDXL Turbo scheduler/window/regional sampler nodes
- `nodes/cep_mask.py`: mask and latent noise-mask utility nodes
- `nodes/cep_output.py`: in-memory image output node
- `tests/test_nodes.py`: unit tests

## Node Index

- `CEPSamplerCustomAdvanced`
- `CEPSigmasStepRange`
- `CEPRootSeed`
- `CEPNextSeed`
- `CEPSDXLTurboScheduler`
- `CEPSDXLTurboSigmaWindow`
- `CEPSDXLTurboRegionalSampler`
- `CEPMaskInvert`
- `CEPMaskThreshold`
- `CEPLatentSetNoiseMask`
- `CEPLatentClearNoiseMask`
- `CEPImageOutput`

## `CEPSamplerCustomAdvanced`

Purpose:
SamplerCustom-compatible node using explicit `SIGMAS` input.

Inputs:
- `model` (`MODEL`)
- `noise_mode` (`enable` / `disable`)
- `background_noise_mode` (`disable` / `per_step_masked`)
- `noise_strength` (`FLOAT`, 0..1)
- `noise_seed` (`INT`)
- `cfg` (`FLOAT`)
- `positive` (`CONDITIONING`)
- `negative` (`CONDITIONING`)
- `sampler` (`SAMPLER`)
- `sigmas` (`SIGMAS`)
- `latent_image` (`LATENT`)
- `background_mask` (`MASK`, required when `background_noise_mode=per_step_masked`)

Outputs:
- `output` (`LATENT`)

Internal behavior:
- Uses latent `noise_mask` if present.
- Consumes incoming `sigmas` exactly as provided.
- Applies masked noise only when `noise_mode=enable`.
- In `background_noise_mode=per_step_masked`, re-noises only the background mask every call and
  applies denoise updates to that same background mask region.
- Scales prepared noise tensor by `noise_strength`.
- On first hop, `noise_mode=enable` uses sampler `add_noise` semantics.
- On chained hops produced by this same node, `noise_mode=enable` switches to masked latent perturbation and runs sampler with `add_noise=disable` to avoid full-step reinitialization.

Notes:
- This node does not generate sigmas; it consumes them.
- Step range selection is handled upstream via `CEPSigmasStepRange`.

---

## `CEPSigmasStepRange`

Purpose:
Utility node to slice a `SIGMAS` tensor with strict step-range validation.

Inputs:
- `sigmas` (`SIGMAS`)
- `start_at_step` (`INT`)
- `end_at_step` (`INT`)
- `return_with_leftover_noise` (`enable` / `disable`)

Outputs:
- `sigmas` (`SIGMAS`)

Internal behavior:
- Raises an error when range is out of bounds.
- Raises an error when `end_at_step <= start_at_step`.
- Returns a sliced sigma tensor.
- Optionally forces final sigma to `0.0` when `return_with_leftover_noise=disable`.

Use it when:
- You want to inspect, branch, or reuse exact sigma windows outside the advanced sampler node.

---

## `CEPRootSeed`

Purpose:
Pure deterministic helper that emits the root seed value.

Inputs:
- `seed` (`INT`, 0..`0xFFFFFFFFFFFFFFFF`)

Outputs:
- `seed` (`INT`)

Internal behavior:
- Returns the provided seed unchanged (clamped to valid range).

Use it when:
- You want explicit seed roots in graph wiring.

---

## `CEPNextSeed`

Purpose:
Pure deterministic helper that returns the next seed from an input seed.

Inputs:
- `seed` (`INT`, 0..`0xFFFFFFFFFFFFFFFF`)

Outputs:
- `seed` (`INT`)

Internal behavior:
- Returns `seed + 1`.
- Clamps to `0xFFFFFFFFFFFFFFFF` at overflow boundary.

Use it when:
- You want deterministic seed chains (`root -> next -> next -> ...`) in workflows.

---

## `CEPSDXLTurboScheduler`

Purpose:
Generate SDXL Turbo-compatible sigma schedule from `steps` + `denoise`.

Inputs:
- `model` (`MODEL`)
- `steps` (`INT`, 1..10)
- `denoise` (`FLOAT`, 0..1)

Outputs:
- `sigmas` (`SIGMAS`)

Internal behavior:
- Uses SDXL Turbo timestep table (10 turbo steps).
- Interpolates sigma start position from `denoise`.
- Appends terminal `0.0` sigma.

Use it when:
- You want turbo-consistent sigma generation for `CEPSamplerCustomAdvanced`.

---

## `CEPSDXLTurboSigmaWindow`

Purpose:
Return a single one-step sigma window from SDXL Turbo schedule.

Inputs:
- `model` (`MODEL`)
- `steps` (`INT`, 1..10)
- `denoise` (`FLOAT`, 0..1)
- `step_index` (`INT`, 0..9)

Outputs:
- `sigmas` (`SIGMAS`), length 2 (`[sigma_i, sigma_{i+1}]`)

Internal behavior:
- Builds full turbo sigma schedule with `steps` and `denoise`.
- Extracts exactly one adjacent sigma pair at `step_index`.

Use it when:
- You are manually driving one-step-at-a-time loops in workflow graphs.

---

## `CEPSDXLTurboRegionalSampler`

Purpose:
Single node that performs alternating regional inpaint passes internally.

Inputs:
- `model` (`MODEL`)
- `add_noise` (`BOOLEAN`)
- `noise_seed` (`INT`)
- `cfg` (`FLOAT`)
- `positive` (`CONDITIONING`)
- `negative` (`CONDITIONING`)
- `sampler` (`SAMPLER`)
- `latent_image` (`LATENT`)
- `background_mask` (`MASK`)
- `steps` (`INT`, 1..10)
- `denoise` (`FLOAT`, 0..1) for foreground pass

Outputs:
- `output` (`LATENT`)

Internal behavior (per user step):
1. Background pass on `background_mask` using turbo sigma window from denoise `1.0`.
2. Foreground pass on inverted mask (`1 - background_mask`) using turbo sigma window from user `denoise`.
3. Seeds advance per internal pass: `seed + 0, +1, +2, +3, ...`.

Mask semantics:
- White in `background_mask` is active in pass 1.
- Black in `background_mask` is active in pass 2 (because of inversion).

When to use:
- You want one external node with built-in alternating background/foreground behavior.

---

## `CEPMaskInvert`

Purpose:
Invert a mask.

Inputs:
- `mask` (`MASK`)

Outputs:
- `mask` (`MASK`)

Internal behavior:
- Normalizes input mask to float `[0,1]` then returns `1 - mask`.

---

## `CEPMaskThreshold`

Purpose:
Binarize a mask with a fixed threshold.

Inputs:
- `mask` (`MASK`)
- `threshold` (`FLOAT`, 0..1)

Outputs:
- `mask` (`MASK`)

Internal behavior:
- Normalizes input to float `[0,1]`.
- Returns `1.0` where `mask >= threshold`, else `0.0`.

---

## `CEPLatentSetNoiseMask`

Purpose:
Attach a `noise_mask` field to a latent dictionary.

Inputs:
- `latent_image` (`LATENT`)
- `noise_mask` (`MASK`)

Outputs:
- `latent_image` (`LATENT`) with `noise_mask`

Internal behavior:
- Copies latent dictionary.
- Normalizes mask and writes it to `latent["noise_mask"]`.

Use it when:
- You want masked behavior in sampler nodes that read noise masks from latent.

---

## `CEPLatentClearNoiseMask`

Purpose:
Remove latent `noise_mask` field.

Inputs:
- `latent_image` (`LATENT`)

Outputs:
- `latent_image` (`LATENT`) without `noise_mask`

Internal behavior:
- Copies latent dictionary.
- Removes key if present.

---

## `CEPImageOutput`

Purpose:
Output images as in-memory data URLs (no file saving).

Inputs:
- `images` (`IMAGE`)

Outputs:
- Output node UI payload only (no typed output pins)

Internal behavior:
- Flattens nested or batched image tensors.
- Encodes each frame to WebP data URL.
- Emits in `ui.images` only.

---

## Shared Internal Rules

These apply across multiple nodes:

- Latents are normalized with `fix_empty_latent_channels`.
- `downscale_ratio_spacial` is removed from final sampled latents.
- Masks are clamped to `[0,1]` and normalized to supported shapes.
- Sampling uses `comfy.sample.sample_custom(...)`.
- Progress bar callback is disabled when Comfy progress bar is disabled.

## Edge Cases and Validation

- Non-dict LATENT inputs raise errors.
- Missing `latent_image["samples"]` raises errors.
- Nested MASK tensors are rejected.
- Invalid 4D mask channel layout raises errors.
- Invalid step windows now raise explicit errors.

## Example Wiring Patterns

### Pattern A: Manual Turbo Step Control

1. `CEPSDXLTurboScheduler` -> full `sigmas`
2. `CEPSigmasStepRange` -> selected window
3. `CEPLatentSetNoiseMask` (optional)
4. `CEPSamplerCustomAdvanced`

### Pattern B: KSamplerAdvanced-style with explicit sigma source

1. `CEPSDXLTurboScheduler`
2. `CEPSigmasStepRange` with `start_at_step` / `end_at_step`
3. `CEPSamplerCustomAdvanced`

### Pattern C: One-node alternating regional sampling

1. `CEPSDXLTurboRegionalSampler`
2. `VAEDecode`
3. `CEPImageOutput`

## Development

Run tests:

```bash
python tests/test_nodes.py
```

Cache policy:
- `.gitignore` includes `__pycache__/` and `*.py[cod]`
