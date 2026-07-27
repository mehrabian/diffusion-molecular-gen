# Project Log — diffusion-molecular-gen

## Decisions

- Learn diffusion on a 2D toy DDPM before any molecular/EGNN code — the three equations are goal #1 and the conceptual spine; molecular complexity would hide them · revisit after the gut-check (noise magnitude at large vs small t) lands and the toy PNG is read → concept: diffusion-three-equations
- Train the denoiser to predict noise ε, not clean x₀ — algebraically equivalent but empirically stabler, and the predicted noise is the score / cleanup direction · revisit only if a later flow-matching or x₀-prediction variant clearly wins on molecules → concept: noise-prediction-objective
- Condition the denoiser on t (sin/cos embed); without it the net cannot know how hard to push and collapses to a blurry blob · revisit if a schedule-free / continuous-time parameterization makes explicit t redundant → concept: time-conditioning-denoiser
- Teach hard equations as machines (name each piece’s job, push extremes, pin one picture) before writing model code — sticks better than password-style formula dumps · revisit when a topic is already familiar → concept: equations-as-machines
- Centralize tunables in `00-config.py` and save plots under `results/` — project conventions for multi-file growth · revisit if the repo stays single-script forever

## Dead ends

## Open questions

- Gut check: at large t (almost pure noise) vs small t (barely fogged), should ||ε_θ|| be big or small, and why? · next: answer after running the toy, then scaffold molecular repo
- What GPU model / VRAM is available? · next: sizes the EGNN / QM9 training budget for Phases 3–5
- Cut T from 200→15 trades quality for speed — is that the exact lever that later motivates flow matching here? · next: run the ablation, then decide when to introduce FM

## Glossary

- ᾱ_t (abar) — signal-survival dial in [1→0]; weights clean signal vs noise in the closed-form forward step (*project term* for the schedule product)
- Forward process — fixed, known corruption x₀→x_t; no learning
- Reverse / sampling — walk t from T→0, subtracting predicted noise (plus fresh noise except at t=0)
- ε_θ(x_t, t) — the denoiser: network that guesses the noise that was added
- DDPM — Denoising Diffusion Probabilistic Model; this toy is a minimal DDPM on 2D points
- EGNN — Equivariant Graph Neural Network; planned molecular denoiser so rotated molecules get rotated noise predictions
