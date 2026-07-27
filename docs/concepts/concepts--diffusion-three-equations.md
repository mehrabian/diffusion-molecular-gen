# Diffusion three equations   depth ●●○
Gist: A diffusion model is only three moves — fixed forward noising, train by guessing the noise, generate by running that guesser from pure noise back to data.
Logic: Learning only has to invert a *known* corruption; closed-form jumps to any noise level make training cheap; generation is the learned inverse walk.
Picture: A photo dissolves into TV static notch by notch; the network’s only job is to un-dissolve by one notch, given the notch number.
Connects: noise-prediction-objective (special-case-of), time-conditioning-denoiser (supports), equations-as-machines (explained-by)
Cue: “What’s actually being learned in a diffusion model?”
Trap: Thinking the network must perfectly recover the original — it estimates the most plausible cleaner state; that estimate-gap is why it is generative.
Trigger: Starting any generative project that cites diffusion / DDPM / score-based models.
— L2: Forward: x_t = √ᾱ_t x₀ + √(1−ᾱ_t) ε. ᾱ_t is the signal-survival dial (1=clean, 0=static). Objective: L=||ε−ε_θ(x_t,t)||². Sampling: start from N(0,I), step t=T→0 subtracting scaled predicted noise and re-adding a little fresh noise until the end.
— L3: Domain only swaps the representation of x₀ and the architecture of ε_θ (e.g. 2D points+MLP vs atom coords+EGNN); the three equations stay the spine.
