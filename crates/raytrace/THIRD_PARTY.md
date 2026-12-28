# Third-party code and formulas

The CPU path tracer and the GPU preset path tracers in this crate are licensed under
`MIT OR Apache-2.0`, like the repository, except where a ported or adapted work keeps its own
licence (the Khronos PBR Neutral tone mapper stays under Apache-2.0 only). Notices are carried
from the standalone prototypes in `examples/3d-art/{hearts-quill,jelly-glass,toys}`.

## Khronos PBR Neutral tone mapper (Apache-2.0)

- `neutral` in `src/post.rs` and in `src/gpu/jelly_glass/post.rs` and `src/gpu/toys/post.rs`,
  `tone` in `src/post.rs`, and the highlight compression in `src/gpu/jelly_glass/post.rs`.
- Source: `PBR_Neutral/pbrNeutral.glsl` in <https://github.com/KhronosGroup/ToneMapping>.
- Copyright 2024 The Khronos Group, Inc.
- Licensed under the Apache License, Version 2.0 (<http://www.apache.org/licenses/LICENSE-2.0>);

## Inigo Quilez (MIT)

Distance functions, the quadratic smooth minimum, the SDF normal estimate and the cosine palette
used by the GPU shaders (`src/gpu/jelly_glass/{common,jelly,glass}.wgsl`,
`src/gpu/toys/shader.wgsl`):

- `smin`/`smax` — <https://iquilezles.org/articles/smin/>
- `capsule_sd`, `torus`, `round_box` and shape distances —
  <https://iquilezles.org/articles/distfunctions/>
- `normal_of` / `obj_normal` — <https://iquilezles.org/articles/normalsSDF/>
- cosine colour palette — <https://iquilezles.org/articles/palettes/>

MIT License, Copyright (c) Inigo Quilez (full text below).

## PCG hash (MIT or Apache-2.0)

`pcg_hash` in the GPU shaders and `hash` in `src/gpu/jelly_glass/post.rs`: one LCG step and the
RXS-M-XS output permutation from `include/pcg_variants.h` of the PCG library
(<https://github.com/imneme/pcg-c>). Copyright (c) 2014-2017 Melissa O'Neill and PCG Project
contributors. Used under MIT.

## Public domain

- `hash` in `src/rng.rs` and `hash_u32` in the GPU shaders: hash-prospector lowbias32
  (<https://github.com/skeeto/hash-prospector>, Unlicense).
- `Rng` in `src/gpu/toys/math.rs`: SplitMix64 by Sebastiano Vigna
  (<https://prng.di.unimi.it/splitmix64.c>, public domain).

## Published methods and formulas

- Sobol (1967) two-dimensional sequence and Owen (1995) scrambling; Burley, "Practical Hash-based
  Owen Scrambling" (2020).
- GGX distribution and Smith masking (Walter et al., 2007); visible-normal sampling (Heitz,
  2018; spherical-cap form of Dupuy and Benyoub, 2023); Schlick Fresnel (1994); power heuristic
  for multiple importance sampling (Veach and Guibas, 1995).
- Möller and Trumbore (1997) ray-triangle intersection; binned SAH construction (Wald, 2007).
- Poisson inflation (Baran and Lehtinen, "Notes on Inflating Curves", 2009; Shortley-Weller
  differences, red-black SOR and marching squares).
- Wyman, Sloan and Shirley (2013) analytic CIE colour-matching fit; Martin Roberts R4
  low-discrepancy sequence; sRGB transfer (IEC 61966-2-1); Fresnel equations and Cauchy
  dispersion.
- Interleaved gradient noise dither (Jimenez, 2014); edge-avoiding à-trous wavelet filter
  (Dammertz et al., 2010) and variance-guided filtering (Schied et al., 2017).
- Heitz, "Sampling the GGX Distribution of Visible Normals" (2018) spherical-cap sampling as
  described by Dupuy and Benyoub, "Sampling Visible GGX Normals with Spherical Caps" (2023).

## MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
