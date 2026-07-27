# Time conditioning denoiser   depth ●●○
Gist: The denoiser must see the noise level t — without it, light fog and near-static look like the same input regime and the right cleanup strength is unknowable.
Logic: Optimal step size / residual magnitude varies wildly across the schedule; t is the dial that says how hard to push.
Picture: A cleanup crew handed a room with no clue whether it’s dusty or buried in ash — same tools, wrong force either way.
Connects: diffusion-three-equations (supports), noise-prediction-objective (relates)
Cue: Ablating inputs to ε_θ — what happens if you drop t?
Trap: Treating t as a decorative timestamp instead of the force-scale for the residual.
Trigger: Debugging a blurry / collapsed generative sample, or designing the conditioner for a denoiser.
— L2: Visible ablation: zero the t embedding → output collapses to a blurry blob; cut T (fewer steps) → faster but rougher — the speed/quality knob.
— L3: Continuous-time / flow models still condition on time or noise scale under another name; the information cannot vanish.
