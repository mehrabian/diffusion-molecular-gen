# Glossary — diffusion molecular gen

Every term used in the Layer 0 tutoring session, grouped by the five regions of
the project map. Central picture: **simulated annealing on a potential energy
surface you never wrote down.** A real conformer sits in a PES basin; the
forward process heats it into an uncorrelated atom gas; a learned force field
(`ε_θ`) anneals the gas back down into a basin.

Format: `term` — what it is · why it matters here · where it lives.

---

## Region 1 — the thermostat (the noise schedule)

- **Forward process (noising)** — the fixed, known corruption that turns a clean
  structure `x₀` into progressively noisier `x_t`. Nothing is learned here; it
  exists only so that the model has a corruption to invert. In the picture: heating.
  · `q_sample()` in `train_conformer.py`.

- **`x₀`, `x_t`, `x_T`** — clean data, data at noise level `t`, and fully noised
  data. Here `x₀` is an `(N,3)` array of heavy-atom coordinates for one reference
  conformer; `x_T` is indistinguishable from `N(0, I)` — the atom gas.

- **`β_t` (beta)** — the variance of noise injected at a single step. Small at
  `t=0`, larger at `t=T`. · `BETA_START_CONF=1e-4`, `BETA_END_CONF=0.02`,
  linearly spaced over `T=1000` in `00-config.py`.

- **`α_t` (alpha)** — `1 − β_t`, the fraction of variance surviving one step.

- **`ᾱ_t` (abar)** — the cumulative product `∏α_s`, i.e. how much of the *original
  signal* survives from step 0 to step `t`. This is the single dial of the whole
  forward process: `ᾱ≈1` means clean, `ᾱ≈0` means pure static.
  · `torch.cumprod(alphas)` in `build_schedule()`.

- **Closed-form jump** — `x_t = √ᾱ_t·x₀ + √(1−ᾱ_t)·ε`. Because `ᾱ` is precomputed
  you can land on any noise level in one shot instead of simulating `t` steps.
  This is what makes training cheap: each batch samples a random `t` per molecule.

- **Noise schedule** — the chosen sequence of `β_t`. Linear here; cosine schedules
  are the common upgrade for image and molecule diffusion.

- **`T` (number of diffusion steps)** — 1000 for conformers, 200 for the 2D toy.
  Sets both sample quality and sampling cost: sampling one conformer costs `T`
  network forward passes. This is the speed/quality lever your project log
  already flags as the motivation for flow matching.

---

## Region 2 — the learned force field (the denoiser)

- **`ε` (epsilon)** — the Gaussian noise actually drawn during the forward step.
  Since you drew it yourself, it is a free and exact training label.

- **`ε_θ`** — the network that guesses `ε` from `(x_t, t, graph)`. Read as a force
  field: input a distorted geometry, output one displacement vector per atom
  pointing toward plausible structure. · `ConformerEGNN.forward()` in `egnn.py`.

- **Noise-prediction objective** — train with `L = ‖ε − ε_θ(x_t,t)‖²`. Algebraically
  interchangeable with predicting `x₀`, but empirically stabler.
  · `loss = ((eps - eps_pred)**2).mean()`.

- **Score / `∇ₓ log p(x)`** — the gradient of log-density: the direction in which a
  configuration becomes more probable. This is the formal name for "force field."
  Exact relation to your network: `∇ log p_t(x_t) = −ε_θ(x_t,t) / √(1−ᾱ_t)`.
  Predicting noise *is* score estimation with a scale factor.

- **Annealed Langevin dynamics** — the sampling scheme this resembles: repeatedly
  step along the score and add a small random kick, while lowering the noise
  scale. The "add fresh noise except at `t=0`" line in your sampler is the kick.

- **Reverse / ancestral sampling** — walk `t = T → 0`, at each step subtracting the
  scaled predicted noise and re-adding a little fresh noise. · the `for t_step in
  reversed(range(T))` loop in `sample_conformers.py`.

- **Conservative vs non-conservative field** — a true physical force field is the
  gradient of a scalar energy (conservative). `ε_θ` is a free-form network output,
  so nothing forces it to be any energy's gradient. This is the first honest crack
  in the annealing metaphor.

- **Time conditioning** — feeding `t` into the network so it knows how hard to
  push. Without it, "lightly warmed" and "fully gaseous" look like the same input
  regime and the correct residual magnitude is unknowable; samples collapse to a
  blob. · `t_embed()` in `egnn.py`.

- **Sinusoidal (sin/cos) time embedding** — encoding scalar `t` as periodic features
  before an MLP, so nearby noise levels get similar-but-distinguishable codes.
  Your version uses a single sin/cos pair on `t/T`, which is a minimal variant of
  the usual multi-frequency Fourier embedding.

- **DDPM** — Denoising Diffusion Probabilistic Model (Ho et al. 2020): the
  three-equation recipe above. Both `toy_diffusion.py` and `train_conformer.py`
  are DDPMs; only the representation of `x₀` and the architecture of `ε_θ` differ.

---

## Region 3 — symmetry (equivariance)

- **Lab frame** — the arbitrary coordinate system your numbers happen to be
  written in. Physics doesn't have one; a model that behaves differently when you
  rotate the input has silently learned about your frame instead of the molecule.

- **Invariance** — output unchanged when the input is transformed. Interatomic
  distances are rotation- and translation-invariant, which is why they, and only
  they, are safe to feed the message MLP.

- **Equivariance** — output transforms *the same way* the input did: rotate the
  molecule by `R` and every predicted displacement rotates by `R` too. Forces are
  equivariant; energies are invariant.

- **`E(n)` / `SE(3)` / `O(3)`** — symmetry groups. `SE(3)` = rotations +
  translations. `E(3)` additionally includes reflections. An EGNN built purely on
  distances is equivariant to the *larger* `E(n)` group — stronger than needed,
  and the reason it cannot distinguish mirror images (see chirality).

- **EGNN (E(n)-equivariant graph neural network)** — Satorras et al. 2021.
  Alternates an invariant node-feature update with a coordinate update that moves
  each atom along the displacement vectors to its neighbours, scaled by a learned
  weight. Equivariance holds by construction, not by training.

- **Displacement vector** — `x_i − x_j`. The only vector-valued quantity in the
  layer; multiplying it by a scalar computed from invariants keeps everything
  equivariant. · `diff * self.coord_mlp(msg)` in `EGNNLayer.forward()`.

- **Why the output is `x_in − x_out`** — the predicted noise must be a vector that
  rotates with the molecule. A displacement between two equivariant coordinate
  sets is equivariant; an MLP head on the invariant features `h` would return a
  frame-independent vector, which is a silent equivariance bug.

- **Message passing** — the graph-net loop: build a message per edge from the two
  endpoint features, aggregate messages per node, update the node. · `message_mlp`
  → `unsorted_segment_sum` → `node_mlp`.

- **Zero centre-of-mass (zero-CoM) subspace** — coordinates only mean something up
  to translation, so diffusion for molecules is normally run in the subspace where
  the mean position is zero. Your `forward()` subtracts the per-molecule mean from
  `eps` before returning it. Worth verifying: the target `eps` drawn in `q_sample`
  is *not* mean-subtracted, so the projected prediction can never match its CoM
  component — a possible irreducible loss floor. Flagged for Layer 3.

- **Chirality / enantiomers** — mirror-image stereoisomers (R vs S). Enantiomers
  have *identical* interatomic distance matrices, so a purely distance-based
  network cannot tell them apart and may generate either. Real constraint on this
  architecture, not a bug in your code.

- **Equivariance test** — numerically rotate/translate the input and check the
  output transforms identically. · `test_equivariance.py`; your log shows
  `max|err| = 6.7e-08` for rotation, `2.1e-07` for translation.

---

## Region 4 — which surface (conditioning and data)

- **Conformer** — one specific 3D arrangement of a molecule's atoms with bonds
  intact; different conformers differ by rotations about single bonds and other
  soft degrees of freedom, not by connectivity.

- **Conformer ensemble** — the set of conformers a molecule actually adopts, with
  populations. This is the object you're modelling: `p(x | bond graph)`.

- **PES (potential energy surface)** — energy as a function of all atomic
  coordinates. Conformers are its local minima ("basins"); barriers between basins
  are torsional rotations.

- **Boltzmann distribution** — the physically correct population of states,
  `p ∝ exp(−E/kT)`. The honest limit of this project: you are learning the
  distribution of a *dataset* of conformers, which is itself an approximation of
  the Boltzmann ensemble.

- **Torsion (dihedral) angle** — rotation about a single bond; the soft coordinate
  that generates most conformational diversity. Torsional Diffusion exploits this
  by diffusing only these angles.

- **Bond graph** — atoms as nodes, bonds as typed edges. Tells the denoiser *which
  molecule's* surface it is annealing on. · `edge_index`, `edge_type` in
  `data_geom.py`.

- **Atom types** — here atomic numbers `(1, 6, 7, 8, 9)` = H, C, N, O, F, embedded
  as learned vectors. · `ATOM_TYPES`, `atom_emb`.

- **Heavy atoms** — everything except hydrogen. The standard COV/MAT protocol drops
  H, so training and eval both work on heavy-atom coordinates.

- **SMILES** — the string encoding of a molecular graph, used as the grouping key
  for reference conformers. Your CHANGELOG records a real trap: identical SMILES
  with different atomizations had to be keyed by `smiles + atom_type` signature.

- **Radical** — a molecule with an unpaired electron; RDKit keeps explicit
  hydrogens on radicals, which is what broke the naive `RemoveHs` heavy-atom count
  in `data_geom.py`.

- **GEOM** — the conformer dataset (Axelrod & Gómez-Bombarelli, 2022), built by
  metadynamics conformer search at semi-empirical (GFN2-xTB / CREST) level.

- **QM9 / GEOM-QM9** — QM9 is the classic set of small organic molecules (≤9 heavy
  atoms, CHONF); GEOM-QM9 is the GEOM conformer ensembles for those molecules.
  The subset your project trains and evaluates on.

- **Graph conditioning** — supplying the graph as input rather than training one
  model per molecule. Without it you'd have a single average force field for all
  of chemistry, which generates nothing valid.

- **Batching as one disconnected graph** — variable-size molecules are concatenated
  into a single node list with edge indices offset, plus a `batch_index` saying
  which molecule each atom belongs to. This is why `t` is per-molecule and gets
  broadcast to atoms via `abar[t][batch_index]`. · `collate_molecules()`.

---

## Region 5 — the scoreboard (evaluation)

- **RMSD** — root-mean-square deviation between two matched sets of coordinates;
  the distance metric between conformers, in Ångströms.

- **Kabsch algorithm** — SVD-based computation of the optimal rotation aligning two
  coordinate sets after centring, with a determinant correction so the "rotation"
  isn't secretly a reflection. Needed because a rotated conformer is the *same*
  conformer — the same symmetry statement as Region 3, appearing in the metric
  instead of the model. · `kabsch_rmsd()` in `eval_covmat.py`.

- **`δ` (delta)** — the RMSD threshold for counting a match: 0.5 Å for GEOM-QM9,
  1.25 Å for GEOM-Drugs. Nothing physical, just the community's convention.

- **COV-R (coverage–recall)** — fraction of *reference* conformers that have at
  least one generated conformer within `δ`. Answers: did you find all the basins?
  Measures diversity.

- **MAT-R (matching–recall)** — mean over references of the RMSD to the closest
  generated conformer. The continuous version of COV-R; lower is better.

- **COV-P / MAT-P (precision)** — the same two numbers with the roles swapped, over
  *generated* conformers. Answers: are the structures you produced actually real?
  Measures quality. A model can win recall by spraying diverse garbage; precision
  is what catches that.

- **2× generation multiplier** — the protocol generates twice as many conformers as
  the molecule has references, so recall and precision are compared on a fixed
  budget across methods. · `GEN_MULTIPLIER = 2`.

- **RDKit** — the open-source cheminformatics toolkit providing your baseline,
  graph handling, and MMFF energies.

- **ETKDG** — Experimental-Torsion Knowledge Distance Geometry, RDKit's default
  conformer generator: distance-geometry embedding with torsion preferences taken
  from crystallographic data. The tool chemists actually use, hence the baseline
  to beat. · your result: COV-R mean 0.832, MAT-R mean 0.344 Å.

- **MMFF (MMFF94)** — Merck Molecular Force Field, a classical parameterized force
  field. Used two ways here: as an optional post-hoc relaxation of baseline
  conformers, and as an independent physical check on generated ones.
  · `validate_energy.py`.

- **Energy gap** — MMFF energy of a generated conformer minus that of a relaxed
  reference. A physics-side sanity check that COV/MAT cannot provide: a structure
  can be RMSD-close and still have absurd energy.

- **GeoDiff** — Xu et al., ICLR 2022; coordinate-space diffusion on molecular
  conformers. The published comparison point stored in `sample_conformers.py`
  (GEOM-QM9, no force-field relaxation: COV-R 0.901, MAT-R 0.209 Å).

- **GeoMol** — Ganea et al., NeurIPS 2021; predicts local structure plus torsions
  instead of diffusing coordinates.

- **Torsional Diffusion** — Jing et al., NeurIPS 2022; diffuses only torsion angles
  on the hypertorus and delegates bond lengths and angles to RDKit. The natural
  next comparison once your coordinate diffusion works.

---

## Training mechanics used along the way

- **MSE loss** — mean squared error; the whole learning signal here.

- **SiLU** — smooth activation (`x·sigmoid(x)`), standard in EGNNs and diffusion nets.

- **Gradient clipping** — capping the gradient norm (at 1.0 here) so one pathological
  molecule can't blow up the weights.

- **Scatter add (`unsorted_segment_sum` / `_mean`)** — summing or averaging
  edge-level messages into their destination nodes via `index_add_`. The
  aggregation step of message passing, written by hand instead of via PyG.

- **Embedding** — a lookup table mapping a discrete code (atom type, bond type) to
  a learned vector.

- **Checkpoint** — saved model + optimizer state, written every
  `CHECKPOINT_EVERY = 10` epochs to `checkpoints/`.
