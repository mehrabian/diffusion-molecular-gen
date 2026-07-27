# Noise prediction objective   depth ●●○
Gist: Train the denoiser to predict the noise that was added, not the clean sample — same algebra, stabler training, and the guess is the cleanup direction (the score).
Logic: Rearranging the forward equation shows ε and x₀ are interchangeable targets; empirics favor ε, and ε points back toward the data manifold.
Picture: Don’t ask “what did the photo look like?” — ask “how much static is in this frame?” Knowing the static lets you wipe it.
Connects: diffusion-three-equations (generalizes), time-conditioning-denoiser (relates)
Cue: Choosing the regression target for a denoiser (ε vs x₀ vs v).
Trap: Assuming x₀-prediction is “more direct therefore better” — directness ≠ training stability.
Trigger: Implementing or abating a diffusion / score-matching training loop.
— L2: Because you generated ε yourself in the forward step, the label is free and exact; MSE on ε is the whole learning story.
— L3: Later parameterizations (v-prediction, flow matching) change the target object but keep the “predict the corruption direction” spirit.
