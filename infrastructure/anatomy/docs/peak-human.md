# Peak human engine: the agreed design

Agreed 2026-11-03 between Claude and Gemini 4 Argon High, from independent designs and the research in the session's report. The owner's rules: a lifelike adult human with full real anatomy, from this engine, not from Meta, no pre-existing templates, from math and measured data, fast, live, driven by the in-app agent. Timings are targets until measured here. Nothing below is proven end to end.

Amendments that override the text below:
- A. Wave-optics vellus diffraction is not in the base system. Cycles' Chiang hair is the base; wave optics is a later experiment that ships only if a measured side-by-side shows a difference.
- B. No model or equation from Meta authors: the skin transport LUT is our own two-layer Monte Carlo in Mitsuba 3 from BioSpec, OMLC, SCAPIS and Weyrich constants, fitted to Cycles' per-channel radius and albedo, plus our own fit for the WebGPU preview. Mentions of the Aliaga-Jarabo decoder below are replaced by this.
- C. Datasets are unverified until downloaded and inspected (Zenodo 8316730, CQ500's face coverage). M0 and M1 depend on neither. M1's bones are whichever beats the other on held-out TotalSegmentator bones: the parametric bones in `anatomy/plan/bones/` or trained SDFs.

What is expected to break first in M1, and the early check for each:
1. Sheet muscles pinching into islands over rib crests: one connected component per muscle label and at least 1.5 mm thickness along each sheet.
2. Fascia tenting across the linea alba and semilunar lines: look at the fascia alone at zero fat under grazing light; gap to the aponeurosis at most 0.5 mm.
3. Fat prisms inverting at tethers: log the minimum det F and the count below 0.1 on every sweep; show the offending elements.
4. Prestrained skin tenting over concave zones: fat volume conservation and a normal gap above 0.2 mm flags lift-off.
5. The visceral cavity ballooning the lean belly: sweep the pressure at 10 % body fat; protrusion against the rib-ASIS line and waist-to-chest against ANSUR II.


## Decisions since signing (2026-11-04)

- Head and vulva are one sheet (`human/sheet.py`), not assembled analytic features: a thin plate over a chart held to measured curves. Assembled features read as a mannequin however tuned; Claude and Argon High agreed this after the first head. A radial chart with its centre behind the eyes keeps the nose's underside single valued.
- The chest and abdomen hold the lungs' air: the mesh's volume target is the densitometric volume plus functional residual capacity (ERS 1993), and the cavity's target too. The abdominal wall is an even sheet on the cavity, drawn in from the costal margin to the pubis, its lower edge on the inguinal V.
- The base body is mirror symmetric by construction. Real asymmetry is a thing to add on purpose.
- Datasets audited by opening their records: MUG500+ is skulls only (no skin, about 230 GB). HSRD-100 is ungated, CC BY 4.0, 10 people, clothed: a face and colour reference, not a body reference. FaceScape needs a signed form. Vulva: no open 3D scan set exists.

## Reconciliation Table (Response to Objections 1–11)

| # | Point | Verdict | What Changes in `design-2` |
|---|---|---|---|
| **1** | **Template in Disguise** (14-zone canonical tet cage) | **ACCEPT** | Deleted the fixed canonical cage. Every body generates its own **per-body field-aligned surface mesh and per-body tetrahedral layer** directly from that body's own implicit fields and caches it. Continuous dial edits reuse that body's cached mesh + convected UV atlas **only while element distortion ($\det\mathbf{F}_e \in [0.35, 2.50], \kappa(\mathbf{F}_e) \le 4.5$), edge drift ($\le 35\%$), and topological crease invariants hold** (Regime A); when violated, the affected segment regenerates a fresh per-body mesh (Regime B). Zero topology is ever shared between two bodies. |
| **2** | **One-Person Bones** (BoneHub Visible Human 3D & NMDID) | **ACCEPT** | `BoneHub/visible-human-3d-models` ($n=1$ per sex) is restricted strictly to a measurement reference; never used to train an auto-decoder. Verified that **NMDID** (`nmdid.unm.edu`) has $1.0\text{ mm}$ ($0.5\text{ mm}$ overlap) whole-body CTs with hands/feet, but requires institutional registration + committee approval and has no hand/foot segmentation masks. Verified two open multi-subject extremity CT sources that *are* immediately downloadable: **Zenodo `10.5281/zenodo.8316730`** (`VSDFullBodyBoneModels`, Fischer et al., $>20$ subjects with segmented foot talus, calcaneus, tarsals, metatarsals, phalanges) and **SimTK Wrist Collection** (multi-subject CT carpals). Hand metacarpals/phalanges and foot rays stay **analytic parametric sweep-surfaces** from multi-subject CT tables (**PMC11436343**, **Cureus 2026**, **PMC13374309**); SDF auto-decoders are used only where multi-subject ($n \ge 20$) training beats the parametric bone on held-out CT Chamfer distance. |
| **3** | **Invented Timings** | **ACCEPT** | Removed all unmeasured point-estimate claims as pass criteria. Every stage time is now stated as an **honest engineering range + explicit bet**, tagged `[TARGET-UNMEASURED]` until M0 measures it on this PC (e.g., S2 muscle packing: $4\text{–}25\text{ s}$, bet $11\text{ s}$; S3 cold surface convergence: $3\text{–}30\text{ s}$, bet $8\text{ s}$; S3 warm fat-dial edit: $0.25\text{–}2.0\text{ s}$, bet $0.7\text{ s}$ proxy / $1.8\text{ s}$ full; final $2048^2$ 256-spp Cycles frame with Random Walk SSS + 470K hair curves: $18\text{–}75\text{ s}$, bet $32\text{ s}$ on 4090+3090 Ti). |
| **4** | **Unvalidated Laws as Blocking Gates** | **ACCEPT** | Split Stage 11 into **(A) Day-One Blocking Gates** (only topological invariants, physical volume/penetration invariants, and directly measured population bounds: watertightness, Reeb 5-digit count, $0$ self-intersections, $0$ bone/muscle penetrations, $\min\det\mathbf{F}_e > 0.05$, volume drift $\le 2\%$, ANSUR II $D_M \le 3.5\sigma$, Hona-Stephan $\pm 3\text{ SD}$, Xiao 2017 CIELAB $\pm 2.5\text{ SD}$, camera $D \ge 1.5\text{ m}$) and **(B) Diagnostic Telemetry** (harmonic relief ratio vs $\cosh(2\pi t/\lambda)^{-1}$, curvature bands $H_{\max}, \kappa_{\min}$, spectral slope), which only report until calibrated against real 3D scans in M1/M2. |
| **5** | **No Real Reference & CAESAR Price** | **ACCEPT** | Corrected CAESAR price to **$\sim 1,095\text{ EUR}$** via WEAR. Adopted a mandatory read-only **Real-Surface Validation & Calibration Set** (used strictly for curvature/relief metrology and visual comparison, never as shape templates): (1) **HuMMan** minimally clothed $0.2\text{ mm}$ 3D scans (+ **CAESAR** if owner purchases it) for surface curvature PSD and fold profiles; (2) **TCIA Head-Neck / CQ500 CTs** preserving external facial skin for paired skull-to-skin validation; (3) Calibrated D65 & cross-polarized portrait/macro photographs across all 6 Fitzpatrick types for blind side-by-sides. |
| **6** | **Mesh Resolution** ($180\text{K}$ cannot carry $2.5\text{ mm}$ folds) | **ACCEPT** | Replaced the $180\text{K}$ uniform mesh with a **Two-Tier Per-Body Adaptive Architecture**: (1) a **$350\text{K}\text{–}500\text{K}$-vertex Mechanics Cage** ($1.5\text{–}4.0\text{ mm}$ graded) for global VBD equilibrium; (2) an **Adaptive $1.2\text{M}\text{–}1.8\text{M}$-vertex Surface Mesh** refined to **$0.25\text{ mm}$** in detail zones (eyelids, lips, nose, ears, fingers/toes/nails, clitoris/labia/glans/prepuce, nipple-areola) and **$0.50\text{ mm}$** along retinacula folds, solved via coupled local domain-decomposition patches. Render-time displacement is restricted strictly to **$<0.25\text{ mm}$** (pores, micro-furrows, friction ridges). |
| **7** | **Muscles as Separate Domains & Muscle Count** | **ACCEPT** | Replaced separate muscle tubes with **Hierarchical 3-Layer Multi-Label Compartment Level-Set Packing** (Voronoi implicit interfaces with volume multipliers per osteofascial compartment for deep/intermediate layers + conformal sliding slabs for superficial crossing sheet/strap muscles like sartorius, pectoralis major, latissimus, trapezius, SCM), eliminating inter-muscle gaps and label aliasing at the source (**Abdrashitov 2021**), followed by per-label Choi-Blemker Laplace fibers and per-body multi-material tets. Committed to an explicit inventory of **238 skeletal muscles** ($117$ bilateral pairs $+ 4$ midline/sphincteric structures, plus continuous intercostal wall and diaphragm). |
| **8** | **Build Order** (Tools & Live View in Phase 8) | **ACCEPT** | Moved the live WebSocket/WebGPU viewer, clickable stage timeline, metrology harness, and core agent tool set (`brief`, `dials`, `sweep`, `measure`, `look`, `inspect`, `diff`, `snapshot`, `status`) to **M0 / M1 Day 1** so the in-app LLM agent ("Bit") drives and inspects every experiment from the very first torso slice. |
| **9** | **Overclaims & Tautological Accuracy Bars** | **ACCEPT** | Removed all "100% guaranteed / mathematically impossible" phrasing and removed accuracy bars on parameters we set directly as dials. Restated all acceptance bars as **emergent, falsifiable predictions** (held-out CT bone Chamfer, emergent girth errors when driven only by stature+mass+sex, held-out CT skull-to-face MAE, curvature PSD alignment against HuMMan/CAESAR scans, pose volume conservation, and blind photograph side-by-sides). Explicitly stated where 4D scan-based film systems still beat this engine (close-up dynamic facial acting and actor-specific likeness). |
| **10** | **Generative Detail** (ISIC LoRA vs Multi-View Low-Denoise vs Physics) | **ACCEPT** | Dropped ISIC lesion patches entirely. Set **100% Deterministic Physics + Procedural Micro-Geometry** as the **default winner**. Defined a blind 3-way M2 head-to-head test (Physics Alone vs. Multi-Camera Low-Denoise G-Buffer Residual vs. Synthetic-Trained UV High-Pass Detail) under rotating lights; any candidate that bakes lighting, blurs pores, or fails to beat Physics Alone in blind macro photo side-by-sides is cut. |
| **11** | **What `claude-design-1` Got Wrong & What Both Missed** | **ADDED** | **Fixed 5 bugs in `claude-design-1`**: (1) S3 scaled skin bending by $t_{\text{fat}}^3$ instead of $h_{\text{skin}}^3$ (which stiffens a $30\text{ mm}$ fat pad by $1,000\times$ into an unbendable plate); (2) S3/S5 applied standing gravity to standing-measured breasts/buttocks without zero-$g$ unloading (causing double ptosis); (3) omitted A1–A5 flexor pulleys, scapulothoracic sliding, knee rollback, and loaded foot navicular drop/plantar windlass; (4) used ex-vivo BioSpec without SCAPIS's $1.7\times$ blue-scattering correction and omitted Xia wave-optics vellus diffraction; (5) left S6 quad/UV remeshing unanchored across dial edits.<br>**Added 4 systems BOTH drafts missed**: (1) **3D Hydrostatic Superficial Venous Relief** ($P_{\text{venous}} = P_{\text{RA}} + \rho g \Delta y$) displacing thin dermis over dorsal hands/forearms/biceps/penis; (2) **Enclosed Intra-Abdominal Visceral Pressure Cavity** ($\Omega_{\text{visc}}$) coupling diaphragm, pelvic floor, and abdominal wall; (3) **Laryngotracheal Cartilage Scaffold** (hyoid, sex-dimorphic $90^\circ\text{ M}/120^\circ\text{ F}$ thyroid cartilage / Adam's apple, cricoid, trachea); (4) **Tissue-Weighted Center-of-Mass (CoM) Balance & Plantar Ground-Reaction Load Solver**. |

---

## 1. The Core Decision

### 1.1 What Produces Shape
**Every millimeter of 3D shape—from the 206 bones, laryngotracheal and nasal/auricular cartilages, intra-abdominal visceral cavity, and 238 compartment-packed skeletal muscles to the deep fascia, two-compartment adipose depots (dSAT + sSAT), hydrostatic superficial veins, retinacula cutis tether network, breasts, pelvic floor, internal/external genitalia, hands, feet, and two-layer skin shell—is produced by deterministic biomechanics, forensic/radiological morphometry, and continuum partial differential equations (PDEs) on per-body grids and meshes.**
**Zero templates, zero shared canonical topology, and zero generative AI models ever touch geometry, proportions, digit count, or contact.**

Specifically, shape is grown inside-out per body:
1. **Skeletal & Cartilage Foundation**: Per-bone auto-decoder Neural SDFs (trained offline on Rigid-Procrustes-aligned multi-subject clinical CT masks where $n \ge 20$ training measurably beats analytic parametric models on held-out CT Chamfer distance) combined with analytic parametric sweep-surfaces for tubular hand/foot rays, coastal/nasal/auricular/laryngotracheal cartilages, assembled along a kinematic chain governed by the **Fully/Raxter 2006** additive anatomical stature equation `[OP]`, **ANSUR II** ($n = 6,068$) conditional covariance `[OP-computed]`, and a **Tissue-Weighted Center-of-Mass (CoM) Ground-Reaction Balance Solver**.
2. **Hierarchical Multi-Label Compartment Muscle Packing + Visceral Cavity**: Rather than isolated muscle tubes in air (which created inter-muscle ruts and fillet shards in v1/v3 of [`design.md`](file:///data/projects/aistudio/infrastructure/anatomy/docs/design.md)), **238 skeletal muscles** are packed inside their anatomical osteofascial compartments as a **3-layer multi-label implicit level set (Voronoi implicit interfaces)** (`[P, Abdrashitov 2021]`) with exact per-muscle volume multipliers matched to **Riem et al. 2025** ($r^2 = 0.76$ bone-to-muscle `[P]`), **Rajagopal 2016** ($V_{\text{LL}} = 47 m h + 1285\text{ cm}^3$ `[P]`), **Ward 2009** (`[OP]`), and **Holzbaur 2007** (`[OP]`), surrounding an enclosed, pressure-balanced **intra-abdominal visceral cavity** $\Omega_{\text{visc}}$. Internal fiber trajectories $\mathbf{d}_1(\mathbf{x}) = \nabla\phi_m / \|\nabla\phi_m\|$ are solved per label by Laplace's equation $\nabla^2\phi_m = 0$ (**Choi & Blemker 2013** `[P]`).
3. **Deep Fascia, Two-Compartment Pressurized Fat, Hydrostatic Veins, Retinacula Tethers & Tensioned Skin**:
   - **Deep Fascia Envelope ($\Gamma_{\text{fascia}}$)**: Morphological closing of bone, cartilage, and packed muscle compartments per segment followed by one-sided obstacle-constrained **Conformal Willmore Flow** (**Crane et al. 2013** `[P]`), overlaid with a **3D hydrostatic superficial venous network** whose cross-sectional relief scales with blood column height below the heart.
   - **Two-Compartment Adipose Layer ($\Omega_{\text{fat}} = \Omega_{\text{dSAT}} \cup \Omega_{\text{sSAT}}$)**: First-class spatial thickness field $t_{\text{fat}}(\mathbf{x})$ biharmonically interpolated from sex/BMI/age ultrasound & DXA tables (`[P, PMC11869708, PMC13406062]`), split across Scarpa's fascia into protective superficial sSAT (pinned near zero over subcutaneous bone landmarks) and BMI-scaling deep dSAT depots, solved as a volume-conserving pressurized Stabler Neo-Hookean layer.
   - **Retinacula Cutis Tether Curves ($\Gamma_{\text{tether}}$)** & **Pre-Stressed Skin Shell ($\Gamma_{\text{skin}}$)**: Zero-rest-length collagen tether springs anchor the dermis to the deep fascia along fixed anatomical folds, while the outer skin membrane carries biaxial Langer tension ($\epsilon_0 \approx 6\%$) and dermal-thickness-cubed bending stiffness $k_b(\mathbf{x}) \propto h_{\text{skin}}(\mathbf{x})^3$.

### 1.2 What Produces Appearance
**Appearance is produced by biophysical spectral light transport in Blender 5.2 Cycles OptiX (cross-validated against Mitsuba 3 `cuda_ad_spectral`), driven by spatially varying physiological parameters:**
- **Two-Layer Spectral Chromophore Skin**: Melanin volume fraction $f_{\text{mel}}$, eumelanin ratio $\phi_{\text{eu}}$, epidermal thickness $t_{\text{epi}}$ (**PMC12209672** 39-site + **PMC12747629** 11-site plantar tables `[OP]`), dermal hemoglobin fraction $f_{\text{blood}}$, oxygenation $\text{SO}_2$, bilirubin, and $\beta$-carotene, using **SCAPIS** ($n = 3,526$ in-vivo human optical properties `[OP, PMC10704088]`), **Weyrich 2006** ($n=149$ `[OP]`), and **Xiao 2017** ($n=960$ CIELAB `[P]`), decoded via a Monte Carlo / **Aliaga & Jarabo June 2026 $K=3$ mixture LUT** (`[OP, arXiv 2606.27604]`).
- **Procedural Sub-$0.25\text{ mm}$ Micro-Geometry**: Regional Poisson-disk pores (**Flament 2015**, $n=2,585$ `[OP]`), **Weiss et al. 2023** (`[OP]`) strain-coupled micro-wrinkle graph, **Schnakenberg reaction-diffusion dermatoglyphics** (`[OP, arXiv 2511.03096]`), and dual-lobe GGX specular (stratum corneum $n=1.40$ + sebum/mucosal film $n=1.48$).
- **Eyes, Teeth, Nails & Hair**: Dielectric cornea ($n=1.376$) + tear film & 3D meniscus + **Hammer 1995** scattering sclera (`[OP]`) + **Lam & Baranoski** spectral iris; **Velinov et al. 2018** (`[OP]`) two-layer enamel/dentin teeth; translucent keratin nails ($n=1.47$) over vascular beds; **Chiang + Xia et al. 2020/2023 wave-optics diffraction** (`[P]`) 3D hair curves at **Sci Rep 2017** follicle densities (`[OP, PMC5451466]`).

### 1.3 Where Generative Models Are Allowed (Only If Proven in a Blind Gate)
**Default is zero generative models anywhere (100% deterministic physics + procedural micro-geometry).**
A generative model is allowed **only** in one optional downstream slot—a **bounded high-pass skin chromophore and sub-$0.10\text{ mm}$ micro-relief detail pass** baked back into UV textures—and **only if** it beats deterministic physics alone in the M2 blind head-to-head test against real macro photographs under rotating light without introducing baked illumination or reprojection blur.

---

## 2. Every Stage in Order

All stage timings below are tagged `[TARGET-UNMEASURED]` until Milestone **M0** measures them on this workstation (RTX 4090 + RTX 3090 Ti + Ryzen 9 9950X3D). Each stage is a pure function of the declared subset of the DNA vector $\mathbf{z}_{\text{DNA}}$ (dials + deterministic seed).

### Stage 0 (S0): Person DNA & Anthropometric Constraint Compiler
- **Input**: User/agent brief or dial edits (sex $\in \{\text{F}, \text{M}\}$, age $A \in [18, 90]\text{ yr}$, stature $H$, mass $M$ or BMI, body-fat fraction $\text{BF}\%$, muscularity $\mu_{\text{musc}}$, seed $s$). Refuses $A < 18$ in code.
- **Output**: Complete **Anatomical DNA Vector** $\mathbf{z}_{\text{DNA}}$ containing log-anthropometric targets, 206 bone lengths/breadths, regional dSAT/sSAT thicknesses, visceral fat volume $V_{\text{visc}}$, 238 muscle volume targets, facial hard/soft tissue priors, and chromophore baselines.
- **Exact Algorithm & Equations**:
  1. Model the 93 log-transformed **ANSUR II** measurements ($n = 4,082\text{ M}, 1,986\text{ F}$ `[OP-computed]`) as a conditional Gaussian $\mathcal{N}(\hat{\boldsymbol{\mu}}_{U|O}, \boldsymbol{\Sigma}_{U|O})$ conditioned on specified dials $\mathbf{y}_O$:
     $$\hat{\boldsymbol{\mu}}_{U|O} = \boldsymbol{\mu}_U + \boldsymbol{\Sigma}_{UO}\boldsymbol{\Sigma}_{OO}^{-1}(\mathbf{y}_O - \boldsymbol{\mu}_O), \qquad \mathbf{y}_U = \hat{\boldsymbol{\mu}}_{U|O} + \boldsymbol{\Sigma}_{U|O}^{1/2}\mathbf{z}_{\text{seed}}, \quad \|\mathbf{z}_{\text{seed}}\|_2 \le 3.0$$
  2. Enforce **Fully/Raxter 2006** additive skeletal stature closure (`[OP]`):
     $$H = 1.009 \left( H_{\text{cranium}} + \sum_{i=\text{C2}}^{\text{L5}} h_i^{\text{vert}} + h_{\text{sacrum}} + L_{\text{femur}}^{\text{bicond}} + L_{\text{tibia}} + H_{\text{talocrural}} \right) - 0.0426\,A + 122.4\text{ mm}$$
     cross-checked against **Trotter-Gleser 1958** long-bone regressions `[OP, PMC10265954]` and the 1,719-adult CT rib-cage envelope `[OP, PMC11445027]`.
  3. Set regional fat depot masses from **NHANES DXA** tables (`[OP]`), site thicknesses from per-site ultrasound tables (`[P, PMC11869708, PMC13406062]`), and skeletal muscle volume from **Riem et al. 2025** ($r^2 = 0.76$ vs bone volume `[P]`) and **Rajagopal 2016** ($V_{\text{LL}} = 47 m h + 1285\text{ cm}^3$ `[P]`).
- **Hardware & Realistic Time `[TARGET-UNMEASURED]`**: **Ryzen 9 9950X3D CCD0** — Range: **$1\text{–}10\text{ ms}$** (Bet: **$3\text{ ms}$**).

### Stage 1 (S1): 206-Bone Skeleton, Cartilage Scaffolds & Balanced Joint Kinematics
- **Input**: $\mathbf{z}_{\text{DNA}}$ skeletal dimensions, posture angles $\boldsymbol{\theta}$, and ground plane.
- **Output**: Narrow-band SDFs and watertight meshes for all 206 bones + costal, nasal, auricular, and laryngotracheal cartilages, origin/insertion attachment patches, and balanced joint transforms $\mathbf{T}_b \in SE(3)$.
- **Exact Algorithm & Equations**:
  1. **Major Bones via Multi-Subject Auto-Decoder SDFs**: 64-d latent, $3\times 256$ SIREN auto-decoders trained offline on Rigid-Procrustes-aligned multi-subject CT masks (**TotalSegmentator CT v2**, 1,228 CTs, CC-BY-4.0 `[P]`; **MUG500+** skulls `[OP]`; **Zenodo `10.5281/zenodo.8316730`** lower-limb/foot tarsals, $n > 20$ `[OP]`; **SimTK Wrist Collection** carpals `[OP]`), decoded onto sparse narrow-band GPU grids (`nvdb` / Warp sparse volumes). *Rule*: Auto-decoders are used only for bone classes where they beat the analytic parametric bone on held-out CT Chamfer distance in M0/M1.
  2. **Hand/Foot Tubular Rays & Laryngotracheal Cartilage via Analytic Implicit Sweeps**: Metacarpals 1–5 (**PMC11436343** `[OP]`), 14 hand phalanges (**Cureus 2026** non-Fibonacci ratios $1.61 / 2.00$ `[OP]`; **Kondo 2017** `[SO]`), metatarsals/foot phalanges (**PMC13374309** `[OP]`), and the **hyoid–thyroid–cricoid–tracheal cartilage scaffold** (thyroid laminae angle $90^\circ\text{ M} / 120^\circ\text{ F}$) are constructed as exact C2 implicit sweep-surfaces from published morphometric tables.
  3. **Anatomical Joint Constraints & CoM Balance**:
     - Swing-twist quaternion cones (**CDC Soucie et al.** $n=674$ `[OP]`), bicondylar knee rollback with ACL/PCL geometry (`[OP, PMC12985072, PMC5220404]`), thumb CMC non-orthogonal saddle axes ($124^\circ \pm 19^\circ$, $9.2\text{ mm}$ offset `[SO]`), and 2:1 scapulothoracic ellipsoid gliding.
     - **Postural Center-of-Mass (CoM) Balance**: Adjusts ankle/hip neutral sway $\Delta\theta_{\text{ankle}}, \Delta\theta_{\text{hip}}$ so the horizontal projection of whole-body CoM $\mathbf{x}_{\text{CoM}}^{\perp}$ lands at the target support point between the calcaneal and metatarsal pads, yielding vertical ground reaction forces $F_{z,L}, F_{z,R}$.
- **Hardware & Realistic Time `[TARGET-UNMEASURED]`**: **RTX 4090** — Cold sparse grid decode: Range **$0.3\text{–}2.5\text{ s}$** (Bet: **$0.8\text{ s}$**); cached FK pose update: Range **$1\text{–}5\text{ ms}$** (Bet: **$2\text{ ms}$**).

### Stage 2 (S2): 238-Muscle 3-Layer Compartment Packing, Visceral Cavity & Laplace Fibers
- **Input**: S1 bone/cartilage narrow-band grids,attachment patches, 238 muscle target volumes $V_m$, visceral cavity target volume $V_{\text{visc}}$, and activations $\mathbf{a} \in [0, 1]^{238}$.
- **Output**: Multi-label compartment level-set grid $L(\mathbf{x}) \in \{0\dots 238\}$, per-muscle orthonormal fiber fields $\mathbf{D}_m(\mathbf{x}) = [\mathbf{d}_1, \mathbf{d}_2, \mathbf{d}_3]$, physiological cross-sectional areas ($\text{PCSA}_m$), and per-body multi-material tetrahedral mesh of the musculoskeletal + visceral core.
- **Exact Algorithm & Equations**:
  1. **Enclosed Intra-Abdominal Visceral Cavity ($\Omega_{\text{visc}}$)**: Bounded superiorly by the thoracic diaphragm dome, inferiorly by the levator ani pelvic floor, posteriorly by the lumbar spine/psoas/iliacus, and anteriorly/laterally by the transversalis fascia, inflated to target volume $V_{\text{visc}}(\text{sex}, \text{age}, \text{BMI}) + \Delta V_{\text{resp}}(t)$.
  2. **Hierarchical 3-Layer Multi-Label Compartment Packing (**Abdrashitov et al. 2021** `[P]`)**:
     - Divide the body into osteofascial compartments bounded by bone and intermuscular septa, stratified into **Layer 1 (Deep)**, **Layer 2 (Intermediate)**, and **Layer 3 (Superficial crossing strap/sheet muscles: pectoralis major, latissimus dorsi, trapezius, sartorius, sternocleidomastoid, platysma, gluteus maximus)**.
     - Within each layer, seed muscle $m$ from its geodesic attachment centerline/sheet $\mathcal{S}_m$ with a weighted signed-distance potential $\psi_m(\mathbf{x}) = d_{\mathcal{S}_m}(\mathbf{x}) - w_m$.
     - Define the smooth Voronoi implicit interface field for each muscle $m$ in its compartment $\mathcal{C}$:
       $$\Phi_m(\mathbf{x}; \mathbf{w}) = \frac{1}{2}\left(\min_{k \in \mathcal{C}\setminus\{m\}} \psi_k(\mathbf{x}) - \psi_m(\mathbf{x})\right)$$
     - Solve a damped Newton system for the weight vector $\mathbf{w} = [w_1\dots w_{238}]^T$ so the zero-sublevel volume of every muscle hits its exact target volume $V_m$ from Stage 0:
       $$V_m(\mathbf{w}) = \int_{\Omega_{\mathcal{C}}} H_{\epsilon}\!\left(\Phi_m(\mathbf{x}; \mathbf{w})\right) dV = V_m^{\text{target}}, \qquad \frac{\partial V_m}{\partial w_k} = \int_{\Gamma_{mk}} \frac{dA}{\|\nabla\Phi_m\|}$$
     - **Why this eliminates muscle lumps at the source**: Adjacent muscles share a single mathematical zero-level interface $\Phi_m = -\Phi_k = 0$ across thin septa with **zero air gaps, zero tube-union bulges, and zero label aliasing**.
  3. **Choi-Blemker Laplace Fiber Solve (`[P]`)**: Inside each packed label $\Omega_m$, solve $\nabla^2\phi_m = 0$ with $\phi_m = 0$ on origin $\Gamma_{O,m}$, $\phi_m = 1$ on insertion $\Gamma_{I,m}$, and $\partial\phi_m/\partial\mathbf{n} = 0$ on lateral septa/epimysium; set $\mathbf{d}_1 = \nabla\phi_m/\|\nabla\phi_m\|$ (rotated by pennation angle $\alpha_m$).
  4. **Per-Body Core Tetrahedralization**: Extract a conforming multi-material tetrahedral mesh directly from the multi-label grid $L(\mathbf{x})$ for the current body.
- **Data & Provenance**: Riem 2025 (71 muscles `[P]`), Ward 2009 (27 lower-limb `[OP]`), Holzbaur 2007 (32 upper-limb `[OP]`), Rajagopal 2016 (`[OP]`), Visible Human 3D reference volumes (`[P]`).
- **Hardware & Realistic Time `[TARGET-UNMEASURED]`**: **RTX 4090** — Cold compartment packing + Laplace fibers + tet extraction: Range **$4\text{–}25\text{ s}$** (Bet: **$11\text{ s}$**); cached on pose/fat edits (**$0\text{ ms}$**).

### Stage 3 (S3): Deep Fascia, Two-Compartment Fat, Hydrostatic Veins, Retinacula Tethers & Skin Equilibrium (Make-or-Break Stage)
- **Input**: S2 bone + packed muscle + visceral core, regional fat targets $t_{\text{dSAT}}, t_{\text{sSAT}}$, breast/buttock/genital parameters, vascularity dial, posture & gravity $\mathbf{g}$.
- **Output**: Equilibrium mechanics skin surface $\Gamma_{\text{skin}}^{\text{mech}}$ ($350\text{K}\text{–}500\text{K}$ vertices), deep fascia surface $\Gamma_{\text{fascia}}$, deformed muscle/fat/breast volumes, and surface Green-Lagrange strain tensor $\mathbf{E}_{\text{skin}}(\mathbf{u})$.
- **Exact Algorithm & Equations**: Detailed in Section 3 below. Solved on GPU via **NVIDIA Warp 1.19 / Newton v1.4 CUDA-graph-captured Vertex Block Descent (VBD)** (**Chen et al. SIGGRAPH 2024** `[P-f]`) with **Offset Geometric Contact (OGC, SIGGRAPH 2025)** (`[S]`) and 2-level geometric multigrid fallback (**RLMuscle** `[P-f]`), preceded by a 3-iteration **Fixed-Point Zero-Gravity Unloading Solve** (`[P, Eiben 2016 / Vavourakis 2016]`) for breasts, buttocks, and scrotum.
- **Hardware & Realistic Time `[TARGET-UNMEASURED]`**: **RTX 4090** — Cold convergence from scratch: Range **$3\text{–}30\text{ s}$** (Bet: **$8\text{ s}$**); warm-started fat-only or tether dial edit on persistent GPU worker: Range **$0.25\text{–}2.0\text{ s}$** (Bet: **$0.7\text{ s}$ proxy, $1.8\text{ s}$ full**).

### Stage 4 (S4): Craniofacial Complex ($0.25\text{ mm}$ Local Narrow-Band Grid)
- **Input**: S1 cranium, mandible, cervical spine & laryngotracheal cartilages; $\mathbf{z}_{\text{DNA}}$ facial dials; FACS action unit activations.
- **Output**: $0.25\text{ mm}$-resolution facial surface mesh spliced seamlessly into the neck/cranium, plus eyeballs, tear meniscus, 32 teeth, gingiva, palate, and tongue.
- **Exact Algorithm & Equations**: Detailed in Section 4.3 below.
- **Hardware & Realistic Time `[TARGET-UNMEASURED]`**: **RTX 4090** — Cold build: Range **$3\text{–}20\text{ s}$** (Bet: **$7\text{ s}$**); localized feature dial edit (e.g., nose/lips): Range **$0.4\text{–}1.8\text{ s}$** (Bet: **$0.8\text{ s}$**).

### Stage 5 (S5): Hands, Feet, Pelvic Floor, Genitalia & Breast Detail ($0.25\text{ mm}$ Local Grids)
- **Input**: S1/S3 extremity & pelvic/thoracic state, ground reaction forces $F_{z,L}, F_{z,R}$, intracavernosal pressure $P_{\text{cav}}$, dartos/areolar tone.
- **Output**: $0.25\text{ mm}$-resolution hands (with nails & pulley-constrained tendons), loaded feet, nipple-areolar complexes, and complete internal/external female or male genitalia spliced watertightly into the body manifold.
- **Exact Algorithm & Equations**: Detailed in Sections 4.4–4.6 below.
- **Hardware & Realistic Time `[TARGET-UNMEASURED]`**: **RTX 4090** — Cold build across all 4 detail zones: Range **$4\text{–}25\text{ s}$** (Bet: **$9\text{ s}$**); single-region dial edit: Range **$0.4\text{–}1.5\text{ s}$** (Bet: **$0.7\text{ s}$**).

### Stage 6 (S6): Per-Body Adaptive Field-Aligned Remesh & Convected Cone-UV Atlas
- **Input**: Assembled multi-resolution body surface ($\sim 1.2\text{M}\text{–}1.8\text{M}$ vertices: $0.25\text{ mm}$ in face/hands/feet/genitals/NAC, $0.50\text{ mm}$ in folds, $1.5\text{–}2.5\text{ mm}$ on trunk/limbs), principal curvature & Langer cleavage fields, retinacula crease curves.
- **Output**: Per-body quad-dominant manifold mesh with an anatomical-cone-anchored 12-UDIM UV atlas.
- **Exact Algorithm & Equations**:
  1. When a character is initialized (or enters Regime B structural regeneration), extract a **per-body field-aligned quad-dominant mesh** whose edge flow aligns with retinacula crease curves $\Gamma_{\text{tether}}$, mucocutaneous boundaries (vermilion border, eyelid margin, Hart's line, nail fold, areolar border), and Langer tension trajectories.
  2. Compute a conformal cone-singularity parameterization (**Soliman et al. 2018**) placing cone singularities at fixed anatomical landmarks (fingertips/toetips, axillae, perineum, crown, ear canal) partitioned into 12 anatomical UDIMs.
  3. **Convected UV Caching across Regime A Edits**: During continuous dial edits (fat, muscle, pose, breast/genital size) that satisfy the Regime A distortion bounds ($\det\mathbf{F}_e \in [0.35, 2.50], \kappa \le 4.5$), the per-body mesh connectivity and UV coordinates $(\mathbf{u}_i)$ remain locked to the material vertices—**zero remeshing and zero UV repacking** occur on continuous dial tweaks!
- **Hardware & Realistic Time `[TARGET-UNMEASURED]`**: **Ryzen 9 9950X3D CCD0 + RTX 4090** — Cold initial remesh + UV unwrap: Range **$3\text{–}25\text{ s}$** (Bet: **$8\text{ s}$**); Regime A dial edit: **$0\text{ ms}$ (cached)**.

### Stage 7 (S7): Biophysical Spectral Appearance, Sub-$0.25\text{ mm}$ Micro-Geometry & Hair
- **Input**: S6 UV-mapped surface, surface strain tensor $\mathbf{E}_{\text{skin}}(\mathbf{u})$, tissue thicknesses, $\mathbf{z}_{\text{DNA}}$ pigment/vascular/hair parameters.
- **Output**:
  1. 12-UDIM spectral chromophore & dual-lobe roughness maps decoded via Monte Carlo / **Aliaga-Jarabo 2026 $K=3$ LUT** (`[OP, arXiv 2606.27604]`);
  2. Up to $16\text{K}$ procedural micro-displacement maps ($<0.25\text{ mm}$ amplitude: **Weiss 2023** `[OP]` strain-coupled micro-wrinkle graph + **Flament 2015** `[OP]` pores + **Schnakenberg** `[OP]` dermatoglyphics + **Biot** compression buckles);
  3. $\sim 350,000$ vellus peach-fuzz + $\sim 120,000$ terminal 3D curve hairs (**Sci Rep 2017** densities `[OP, PMC5451466]`);
  4. Eye, tooth, and nail volumetric/surface shaders;
  5. Streamed **Three.js WebGPU** preview + **Blender 5.2 Cycles OptiX** path-traced frame.
- **Hardware & Realistic Time `[TARGET-UNMEASURED]`**:
  - Chromophore LUT update on RTX 4090: Range **$20\text{–}120\text{ ms}$** (Bet: **$50\text{ ms}$**);
  - Full 12-UDIM micro-geometry + Schnakenberg bake on RTX 3090 Ti: Range **$2\text{–}12\text{ s}$** (Bet: **$5\text{ s}$**);
  - Cycles OptiX first denoised viewport preview ($1024^2$, 8–16 spp + OIDN on RTX 4090): Range **$0.3\text{–}1.2\text{ s}$** (Bet: **$0.55\text{ s}$**);
  - Cycles OptiX final beauty frame ($2048^2$, 256 spp + Random Walk SSS + 470K 3D hair curves + OIDN on 4090 + 3090 Ti): Range **$18\text{–}75\text{ s}$** (Bet: **$32\text{ s}$**).

### Stage 8 (S8): Motion, Real-Time NDG Deformer & Metrology Audit
- **Input**: Posed musculoskeletal/surface state + all generated meshes/maps.
- **Output**:
  1. Live VBD posed surface or baked character-specific **Residual Deformation-Gradient Network (NDG)** (**Nolte et al. Eurographics 2026** `[P-x]`) + **Jin et al. SIGGRAPH 2022** (`[P-x]`) spring jiggle;
  2. Complete Stage 8/11 deterministic metrology report (Day-One Blocking Gates + Diagnostic Telemetry).
- **Hardware & Realistic Time `[TARGET-UNMEASURED]`**: VBD warm-start pose step on 4090: Range **$25\text{–}90\text{ ms}$** (Bet: **$45\text{ ms}$**); NDG + `cuDSS` Poisson step on 4090 (after background 3090 Ti bake): Range **$8\text{–}20\text{ ms}$** (Bet: **$12\text{ ms}$**); Metrology gate on CCD0 + 4090: Range **$15\text{–}60\text{ ms}$** (Bet: **$30\text{ ms}$**).

---

## 3. How the Body Surface Avoids Both Lumps and Blobs, Exactly

### 3.1 Why Earlier Generations Failed
1. **v1 & v3 (Lumps & Shards)**: Separate cylindrical muscle SDFs combined with $\text{smin}_k$ inflated overlapping sheet muscles by $k\ln n$, left inter-muscle gaps that printed through constant-offset skin as tumours, and created $k/4$-thick fillet wedges that meshed into thousands of shards ([`design.md`](file:///data/projects/aistudio/infrastructure/anatomy/docs/design.md)).
2. **v2 (Smooth Blob)**: Outside-in lofted ellipse sections had no spatial fat thickness field $t_{\text{fat}}(\mathbf{x})$, no deep fascia obstacle, and no retinacula cutis tethers, smoothing away subcutaneous bone crests and muscular definition.
3. **Why Naive Shell Bending Fails (`claude-design-1` S3 bug fixed here)**: Scaling membrane bending stiffness by $t_{\text{fat}}^3$ makes thick fat pads ($30\text{ mm}$) $1,000\times$ stiffer in bending than lean zones ($3\text{ mm}$), preventing waist, gluteal, and inguinal folding. Conversely, treating fat as an unpressurized solid elastic layer (**Saito et al. SIGGRAPH 2015, Fig. 11** `[P]`) lets inter-muscle valleys cave inward.

### 3.2 The 5-Part Mathematical Solution in `design-2`
1. **Lumps Removed at the Muscle Source via Multi-Label Compartment Packing (S2)**:
   - Because deep and intermediate muscles are packed via Voronoi implicit interfaces $\Phi_m(\mathbf{x}; \mathbf{w}) = 0$ inside osteofascial compartments (`[P, Abdrashitov 2021]`), muscles meet flatly across thin intermuscular septa with zero air gaps and zero $\text{smin}$ inflation.
2. **Conformal Willmore Deep Fascia Envelope ($\Gamma_{\text{fascia}}$) + 3D Hydrostatic Superficial Veins**:
   - We apply morphological closing with ball radius $R_f(\mathbf{x}) \in [6, 16]\text{ mm}$ to the bone + packed-muscle core $d_{\text{core}}(\mathbf{x}) = 0$ and evolve the envelope under **One-Sided Obstacle-Constrained Conformal Willmore Flow** (**Crane et al. 2013** `[P]`):
     $$\min_{\Gamma_{\text{fascia}}} \int_{\Gamma_{\text{fascia}}} \left( \alpha_{\text{tension}} + \beta_{\text{Willmore}} H^2 \right) dA \qquad \text{s.t.} \quad d_{\text{core}}(\mathbf{x}) \ge 0 \;\forall \mathbf{x} \in \Gamma_{\text{fascia}}$$
     pinned to $d_{\text{core}}(\mathbf{x}) = 0$ along aponeurotic raphes and intermuscular septa (linea alba, semilunar lines, iliotibial tract).
   - Over $\Gamma_{\text{fascia}}$, major superficial veins (cephalic, basilic, median cubital, dorsal metacarpal network, great saphenous, superficial dorsal penile) are modeled as half-cylindrical tubed offsets whose radius $r_v(\mathbf{x})$ responds to hydrostatic blood column pressure below the right atrium:
     $$r_v(\mathbf{x}) = r_{v,0}(\mathbf{x}) \cdot \left(1 + \gamma_{\text{hydro}}\max\!\left(0,\, \rho_{\text{blood}} g (y_{\text{heart}} - y(\mathbf{x}))\right)\right) \cdot \eta_{\text{vasc}}$$
3. **First-Class Two-Compartment Fat Thickness Field $t_{\text{fat}}(\mathbf{x}) = t_{\text{sSAT}}(\mathbf{x}) + t_{\text{dSAT}}(\mathbf{x})$**:
   - Never inferred from skin (HIT showed skin-to-fat inference is no better than chance `[P]`). Instead, per-site targets from clinical ultrasound and DXA tables (`[P, PMC11869708, PMC13406062]`) are interpolated over $\Gamma_{\text{fascia}}$ via the biharmonic PDE $\Delta_{\Gamma}^2 t_{\text{fat}} = 0$ subject to landmark Dirichlet values plus low-frequency seeded individuality:
     - **Superficial sSAT** ($2.5\text{–}8\text{ mm}$) covers the body and thins smoothly to $0.5\text{–}1.5\text{ mm}$ over subcutaneous bony landmarks $\mathcal{B}_{\text{sub}}$ (clavicle, acromion, olecranon, ulnar styloid, ASIS, iliac crest, patella, anterior tibial crest, malleoli, C7–S2 spinous processes);
     - **Deep dSAT** separated by **Scarpa's fascia** expands nonlinearly with BMI/$\text{BF}\%$ in anatomical depots (infraumbilical abdomen, flanks, gluteofemoral pad, submental, upper arm).
4. **Coupled Prismatic Fat Volume Conservation + Dermal-Thickness-Cubed Skin Shell ($\Gamma_{\text{skin}}$)**:
   - We extrude a per-body prismatic/tetrahedral adipose layer $\Omega_{\text{fat}}$ of rest thickness $t_{\text{fat}}(\mathbf{x})$ between $\Gamma_{\text{fascia}}$ and $\Gamma_{\text{skin}}$ and minimize the coupled mechanical energy (**Saito 2015** `[P]`; **SOMA** `[P]`; **Montes Maestre 2026** `[P-f]`):
     $$E(\mathbf{x}, p) = w_s \int_{\Gamma_{\text{skin}}} \left\|\mathbf{F}_t - P_{SO(2)}(\mathbf{F}_t)\right\|_F^2 dA + \int_{\Gamma_{\text{skin}}} k_b\!\left(h_{\text{skin}}(\mathbf{x})\right) (H - H_0)^2 dA + \int_{\Omega_{\text{fat}}} \left(\Psi_{\text{SNH}}(\mathbf{F}) - p(\det\mathbf{F} - 1)\right) dV + \frac{1}{2}\int_{\Gamma_{\text{tether}}} k_{\text{lig}}(\mathbf{x})\|\mathbf{x}_{\text{skin}} - \mathbf{x}_{\text{fascia}}\|^2 ds + \int_{\Gamma_{\text{fascia}}} \Psi_{\text{OGC}}\!\left(d_{\text{fascia}}(\mathbf{x})\right) dA - \int_{\Omega} \rho\,\mathbf{g}\cdot\mathbf{x}\,dV$$
     where:
     - Skin bending stiffness scales strictly with **dermal+epidermal thickness cubed** $k_b(h_{\text{skin}}(\mathbf{x})) = \frac{E_{\text{derm}} h_{\text{skin}}(\mathbf{x})^3}{12(1-\nu^2)}$ using the 39-site **PMC12209672** (`[OP]`) skin thickness table ($h_{\text{skin}} \in [0.8, 2.9]\text{ mm}$);
     - Skin in-plane rest metric carries $6\%$ biaxial Langer tension ($\lambda_{\text{smooth}}^{\text{skin}} \gg \lambda_{\text{smooth}}^{\text{muscle}}$);
     - Fat shear modulus $\mu_{\text{fat}} = 3.0\text{ kPa}$ is much smaller than its bulk modulus $\lambda_{\text{fat}} = 150\text{ kPa}$, so fat behaves as a **pressure-equalized semi-fluid** that naturally attenuates fascial relief of wavelength $\lambda$ according to the elliptic PDE decay $\approx \cosh(2\pi t_{\text{fat}}(\mathbf{x})/\lambda)^{-1}$ (which is measured as a diagnostic in Stage 8/11 rather than applied as an artificial blur filter).
5. **Retinacula Cutis Tether Curves ($\Gamma_{\text{tether}}$)**:
   - Cadaver-backed collagen tether lines (`[P, PMC4815355]`; `[P/S, PMC12803885]`; `[S, Stivala 2021]`—inframammary fold at ribs 4–5, infragluteal fold from ischial ramus to sacrum, inguinal crease, linea alba, semilunar lines, axillary folds, natal cleft, navel ring, and palmar/digital flexion creases) tie $\mathbf{x}_{\text{skin}}$ to $\mathbf{x}_{\text{fascia}}$ via zero-rest-length stiffness $k_{\text{lig}}(\mathbf{x})$ while locally thinning $t_{\text{fat}}(\mathbf{x})$. Because human fold cross-sectional profiles are not tabulated as universal constants in literature, their width $w_j \in [2.5, 7.0]\text{ mm}$ and attenuation $A_j \in [0.65, 0.90]$ are flagged as **calibrated parameters** tuned against `HuMMan`/`CAESAR` scan fold profiles in M1.

---

## 4. How the Skeleton, Muscles, Face, Hands, Feet, Breasts and Genitalia Are Produced, to What Accuracy, and How That Is Measured

*Rule on Accuracy Metrics*: We never claim accuracy on dimensions that our code sets directly as input parameters. Every accuracy metric below tests an **emergent prediction** against held-out clinical CT/MRI data, held-out population covariance, or physical conservation laws.

### 4.1 Skeleton (206 Bones + Costal, Nasal, Auricular & Laryngotracheal Cartilages)
- **Production Method**:
  1. **Multi-Subject Auto-Decoder SDFs Where Multi-Subject CT Exists ($n \ge 20$)**:
     - Major axial and appendicular bone classes (cranium, mandible, 24 mobile vertebrae C1–L5, sacrum, ribs 1–12, sternum, clavicle, scapula, humerus, radius, ulna, os coxae, femur, patella, tibia, fibula) are trained as 64-d latent, $3\times 256$ SIREN auto-decoders on Rigid-Procrustes-aligned masks from **TotalSegmentator CT v2** (1,228 CTs, CC-BY-4.0 `[P]`) and **MUG500+** skulls (CC-BY-4.0 `[OP]`).
     - Foot tarsals/metatarsals are trained/validated on **Zenodo `10.5281/zenodo.8316730`** (`VSDFullBodyBoneModels`, Fischer et al., $>20$ adult subjects, CC-BY-4.0 `[OP]`), and wrist carpals on the **Brown/SimTK Wrist CT Collection** (`[OP]`).
     - **First Test**: Compare each auto-decoder against the analytic parametric bone model on held-out CT scans; keep the auto-decoder only where it achieves lower held-out Chamfer error.
  2. **Analytic Parametric Sweep-Surfaces Where Multi-Subject Segmentation Is Absent**:
     - Tubular hand rays (metacarpals 1–5 from **PMC11436343** `[OP]`; 14 phalanges from **Cureus 2026** non-Fibonacci ratios $1.61$ and $2.00$ `[OP]` + **Kondo 2017** `[SO]`), foot phalanges (**PMC13374309** `[OP]`), costal cartilages, and the **laryngotracheal cartilage scaffold** (hyoid bone, thyroid cartilage with sex-dimorphic $90^\circ\text{ M} / 120^\circ\text{ F}$ laminae angle producing the male Adam's apple prominence, cricoid cartilage, tracheal rings) are generated as analytic $C^2$ implicit sweep-surfaces from published multi-subject tables. One-subject data (`BoneHub/visible-human-3d-models`) is used strictly as a sanity-check reference.
  3. **Kinematic Chain & CoM Balance**: Assembled via **Fully/Raxter 2006** stature equations `[OP]`, vertebral heights (`[OP, Sci Rep 2025, PMC3476578, PMC12504117]`), 1,719-adult rib-cage envelope (`[OP, PMC11445027]`), sex-dimorphic pelvic modes (`[P, PMC7617076]`), anatomical joint cones/rollback/saddle axes, and whole-body tissue-weighted CoM ground-reaction balancing.
- **Emergent Accuracy & Measurement**:
  - Held-out CT bone surface prediction (conditioned only on bone length + sex): target mean Chamfer distance $\le 1.8\text{ mm}$, $HD_{95} \le 3.5\text{ mm}$ on held-out `TotalSegmentator v2` / `Zenodo 8316730` test subjects.
  - Emergent stature closure: Fully/Raxter sum vs Trotter-Gleser long-bone stature regression consistency within $\le 1.5\text{ cm}$ across the 3 SD ANSUR II space.

### 4.2 Muscles (238 Compartment-Packed Volumetric Muscles + Tendons + Ligaments + Visceral Cavity)
- **Production Method**:
  1. **Explicit 238-Muscle Inventory**:
     - **Craniofacial, Masticatory, Extraocular & Lingual**: 38 muscles;
     - **Neck & Hyoid (framing the laryngotracheal scaffold)**: 22 muscles;
     - **Thorax, Abdomen & Spine (enclosing the pressurized visceral cavity $\Omega_{\text{visc}}$)**: 32 muscles + continuous 11-space intercostal wall + thoracic diaphragm;
     - **Pelvic Floor & Perineum**: 10 muscles;
     - **Upper Extremity (Shoulder, Arm, Forearm & 11 Intrinsic Hand Groups)**: 76 muscles;
     - **Lower Extremity (Gluteal, Thigh, Leg & Intrinsic Foot Groups)**: 60 muscles.
  2. **3-Layer Multi-Label Compartment Packing**: Within each osteofascial compartment, deep (Layer 1) and intermediate (Layer 2) muscles are solved as a single multi-label Voronoi implicit level set (`[P, Abdrashitov 2021]`) with damped-Newton volume multipliers hitting **Riem 2025** ($r^2=0.76$ `[P]`), **Rajagopal 2016** ($V_{\text{LL}} = 47 m h + 1285\text{ cm}^3$ `[P]`), **Ward 2009** (`[OP]`), and **Holzbaur 2007** (`[OP]`) volumes; superficial crossing strap/sheet muscles (Layer 3) are packed as conformal sliding slabs over Layer 1–2. *(Note: Trunk and neck individual muscle volume fractions not covered by Riem/Holzbaur/Ward are estimated from Visible Human reference ratios and explicitly flagged as estimates.)*
  3. **Fibers, Tendons & Ligaments**: Per-label **Choi-Blemker** Laplace solve ($\nabla^2\phi_m = 0$ `[P]`), coupled to nonlinear tension-only tendons and joint ligaments (knee ACL $29.7\text{ mm}^2$ / PCL $34.3\text{ mm}^2$ `[OP, PMC5220404, PMC12985072]`, hip iliofemoral $39\text{–}43\text{ N/mm}$ `[OP, PMC5042535]`, free Achilles tendon $74.7\text{ mm}^2, 515\text{ N/mm}$ `[OP, PMC13248229]`).
- **Emergent Accuracy & Measurement**:
  - Emergent segment girth prediction (when driven only by stature $H$, mass $M$, sex, age, and $\text{BF}\%$ without per-segment girth overrides): chest, waist, hip, thigh, calf, upper arm, and forearm girths must land within $\le 1.5\,\text{SD}$ of the **ANSUR II** conditional distribution `[OP-computed]`.
  - Muscle & visceral compartment volume conservation under joint articulation: $|\Delta V / V_0| \le 2.0\%$; emergent joint moment arms within $\pm 3.5\text{ mm}$ of OpenSim `Rajagopal2016.osim` `[OP]`.

### 4.3 Face & Head ($0.25\text{ mm}$ Local Narrow-Band Grid)
- **Production Method**:
  1. **Paired Skull-to-Skin Implicit Depth Field**: Initialized from the **Hona & Stephan 2023 pooled T-Table** ($n > 19,500$, 25 landmarks, $3.5\text{ mm}$ point-estimator floor `[OP, PMC10861615]`) plus sex/age/skeletal-class offsets (`[OP]` Azerbaijani CT $n=300$, Korean CBCT $n=102$, Cambodian ceph $n=300$), upgraded in M3 by training a template-free paired skull-to-skin implicit field on **head-and-neck CTs that preserve the external facial skin surface** (**CQ500** 491 head CTs + **TCIA Head-Neck-PET-CT / HNSCC** collections, registered strictly from intrinsic skull landmarks—never FLAME).
  2. **0.25 mm Procedural Features from Measured Tables**:
     - **Lips**: **Ferrario et al. 2003** ($n=162$ `[OP]`): width $51.9\text{ M}/48.5\text{ F mm}$, philtrum $12.3/10.8\text{ mm}$, vermilion heights $6.84/6.62\text{ mm}$ upper & $8.80/9.09\text{ mm}$ lower, volumes $3.33/2.70\text{ cm}^3$ upper & $2.59/2.22\text{ cm}^3$ lower, Cupid's bow white roll.
     - **Eyes & Eyelids**: Fissure $30.9\text{ M}/29.6\text{ F mm} \times 11.1/11.5\text{ mm}$, lateral canthal tilt $+4.7^\circ/+7.05^\circ$, MRD1 $3.5\text{ mm}$, MRD2 $5.2\text{ mm}$, Hertel globe protrusion $15.8\text{ mm}$ (`[OP, PMC3482776, PMC10371930, PMC4336939]`), tarsal plates, $30\text{–}40$ upper / $20\text{–}30$ lower meibomian orifices, caruncle/plica, and $0.25\text{ mm}$ concave tear meniscus prism.
     - **Nose & Ears**: Alar medial/lateral crura ($0.8\text{–}1.0\text{ mm}$ thick, interdomal pad $3\text{ mm}$ `[OP/SO]`); auricular cartilage scaffold from 671-adult CT (`[OP, World J Radiol 2024]`, length $64.4\text{ M}/60.3\text{ F mm}$ at 18–30 y, growing $+0.15\text{ mm/yr}$).
     - **Oral Cavity**: 4th-order polynomial dental arch ($\text{RMS } 0.45\text{ mm}$ `[SO]`), 32 teeth, gingiva, palate rugae, $90\text{ cm}^3$ incompressible tongue, on the Posselt mandibular border envelope.
  3. **Expressions**: Mimetic muscle FEM (zygomaticus major $44.8\text{ mm}, 14\%$ shortening `[OP, PMC11281949]`; frontalis $52\times 101\text{ mm}$ `[OP, PMC8932476]`; remaining mimetic muscle dimensions flagged as anatomical estimates) coupled with **Montes Maestre 2026** (`[P-f]`) dermal buckling wrinkles.
- **Emergent Accuracy & Measurement**:
  - Held-out CT skull-to-neutral-face surface prediction MAE: $< 3.5\text{ mm}$ with T-table prior alone, targeting $< 2.2\text{ mm}$ after paired CT implicit training in M3.
  - Zero lid-cornea separation/penetration ($0.00\text{–}0.20\text{ mm}$ meniscus contact) across gaze and blink sweeps.

### 4.4 Hands & Feet ($0.25\text{ mm}$ Local Narrow-Band Grids)
- **Production Method**:
  1. **Hands (27 Bones)**: **ANSUR II** external scale (`[OP-computed]`), **PMC11436343** CT metacarpals 1–5 (`[OP]`), **Cureus 2026 / Kondo 2017** phalanges (`[OP/SO]`; distal phalanx apical tuft tables flagged as a small measurement gap filled from Visible Human proportions), **A1–A5 annular pulleys** ($0.10\text{–}0.36\text{ mm}$ thick `[OP, PMC11534144]`), flexion creases tethered at measured joint offsets ($7\text{–}8\text{ mm}$ DIP, $2\text{–}3\text{ mm}$ PIP, $14\text{–}20\text{ mm}$ MCP `[SO]`), dorsal extensor hoods + hydrostatic dorsal venous network + strain blanching, **Shirato 2017** nails (`[OP]`), and **Schnakenberg PDE** fingerprints (`[OP, arXiv 2511.03096]`, ridge density $16.85\text{ M vs } 19.11\text{ F per } 25\text{ mm}^2$ `[OP, PMC8689342]`).
  2. **Feet (26 Bones, Loaded Mechanics)**: **ANSUR II** scale (`[OP-computed]`), **Zenodo `10.5281/zenodo.8316730`** ($n>20$ CT models `[OP]`) + **PMC13374309** volume shares (`[OP]`), standing ground-reaction load $F_{z,L}, F_{z,R}$ producing the measured **navicular drop** ($6.74\text{ mm M} / 8.29\text{ mm F}$ `[OP, PMC13616036]`), **plantar aponeurosis windlass** ($2.56\text{ mm}$ thick `[OP, PMC12373305]`), septal **heel pad** ($13.4\text{ mm}$ unloaded `[OP]`), and **11-site plantar skin thickness map** ($1.41\text{–}2.19\text{ mm}$ `[OP, PMC12747629]`).
- **Emergent Accuracy & Measurement**:
  - Reeb-graph digit count $= 5$ per hand/foot under all poses; flexor tendon bowstringing $< 0.5\text{ mm}$ at $90^\circ$ fist flexion; emergent loaded plantar contact footprint area and arch drop within $\pm 1.5\,\text{SD}$ of published pedobarographic/navicular-drop norms (`[OP, PMC13616036]`).

### 4.5 Breasts ($0.25\text{ mm}$ NAC & $0.50\text{ mm}$ IMF Grid)
- **Production Method**:
  1. Volume sampled from **Coltman** ($n=356$ `[A]`, $48\text{–}3,100\text{ mL}$) and **Regensburg RBSM** (`[P, arXiv 2107.13463]`, $477\text{ L}/481\text{ R mL}$), split into fibroglandular core ($13\text{–}17\%$) and adipose stroma ($83\text{–}87\%$) with **PMC13035888** in-vivo Yeoh constants ($C_1=1.2, C_2=2.0, C_3=4.0\text{ kPa}$ `[P]`), internal **Cooper's suspensory ligaments**, 4th–5th rib periosteal **IMF tether** (`[P/S, PMC12803885]`), and $0.25\text{ mm}$ NAC (**PMC3076012 / PMC7061663** ratios `[P]`).
  2. **Mandatory Zero-Gravity Unloading (`design-1` fix to `claude-design-1`)**: Solved via 3-iteration fixed-point zero-$g$ unloading (`[P, Eiben 2016 / Vavourakis 2016]`) so that when $1g$ standing gravity is applied, the deformed equilibrium matches standing anatomical landmarks without double sagging, and naturally flattens/shifts laterally in supine or arm-raised poses.
- **Emergent Accuracy & Measurement**:
  - Zero-$g$ unloading-to-standing closure residual $\le 0.5\text{ mm}$; emergent standing-to-supine lateral NAC shift ($2.5\text{–}5.5\text{ cm}$) and upper/lower pole curvature distribution within RBSM scan bounds `[P]`.

### 4.6 Pelvic Floor & Genitalia ($0.25\text{ mm}$ Local Narrow-Band Grid)
- **Production Method**:
  Grown as a single continuous watertight manifold attached directly to the pubis, ischiopubic rami, perineal body ($17.5\times 9.7\text{ mm}, E=23.8\text{ kPa}$ `[P, PMC13308972]`), and **levator ani** (puborectalis $6.5\text{ mm}$ U-sling, hiatus $1,631\text{ mm}^2$ `[P, PMC11759434]`; iliococcygeus $C=0.181\text{ MPa}$ `[P, PMC3558919]`):
  1. **Female**: Internal & external clitoral complex and vestibular bulbs from **Longhurst 2023** (`[P]`) and **Bowen 2022** 3D MRI (`[A]`): glans $6.40\times 5.14\text{ mm}$, body $25.46\times 9.00\text{ mm}$, crura $52.41\times 8.71\text{ mm}$, bulbs $52.00\times 10.33\text{ mm}$, hood/collar $23.19\text{ mm}$ (`[P, Zdilla 2026]`); labia minora from **Ortega-Sanchez 2026** ($n=991$ `[P]`: mean length $53.23\text{ mm}$, width $18.28\text{ mm}$, range $5\text{–}60\text{ mm}$, natural L/R asymmetry) solved with **OGC contact** so thin folds coapt and part across hip abduction without self-intersection; labia majora fat pads + Hart's mucocutaneous line; **Luo 2016** 3T MRI H-cross-section vaginal canal ($n=80$ `[P, PMC12297525]`: anterior $63\text{ mm}$, posterior $98\text{ mm}$, widths $17\text{–}45\text{ mm}$, axis angles $90^\circ, 72^\circ, 41^\circ$, rugae, $40\times 25\text{ mm}$ cervix).
  2. **Male**: Paired corpora cavernosa + corpus spongiosum + glans + intact retractable double-layer foreskin or circumcised corona; external baseline from **Veale 2015** ($n=15,521$ `[A]`: flaccid $9.16\text{ cm}$ length / $9.31\text{ cm}$ girth; erect $13.12\text{ cm}$ length / $11.66\text{ cm}$ girth); **hemodynamic erection** driven by intracavernosal pressure $P_{\text{cav}} \in [0.5, 13.3]\text{ kPa}$ inside the **HGO anisotropic tunica albuginea** ($E_L = 8.1\text{ MPa}, E_C = 10.3\text{ MPa}$ `[S, PubMed 38236639]`) + suspensory ligament + hydrostatic superficial dorsal vein; scrotal sac/dartos ($2.1\text{ mm}, E=5.3\text{–}12.8\text{ kPa}$ `[P]`, zero-$g$ unloaded) + testes from **Sotos/Bahk** ($n=1,139$ `[P, PMC3538616, PMC13426236]`: $18.4\text{ mL L} / 18.1\text{ mL R}$, $L/W=1.55, H/W=0.76$, dependent length $7.25\text{ cm}$).
- **Emergent Accuracy & Measurement**:
  - Emergent pressure-volume-stretch trajectory of the HGO tunica albuginea from $P_{\text{cav}} = 0.5\text{ kPa}$ to $13.3\text{ kPa}$ reproducing the Veale flaccid-to-erect axial vs radial expansion ratio without morph targets; $0$ triangle self-intersections across $-10^\circ\text{ to }+60^\circ$ hip abduction and foreskin retraction; vaginal H-lumen coaptation under visceral/levator pressure.

---

## 5. How Skin, Eyes, Teeth, Nails and Body Hair Are Produced and Rendered, and How It Reaches the Look of a Photograph

1. **Two-Layer Spectral Chromophore Skin (SCAPIS-Corrected)**:
   - Per-texel physiological parameters $(f_{\text{mel}}, \phi_{\text{eu}}, t_{\text{epi}}, f_{\text{blood}}, \text{SO}_2, c_{\text{bili}}, c_{\text{car}})$ + space-colonization subcutaneous deoxy-venous tree ($\text{SO}_2 = 0.47$ aligned with the 3D hydrostatic vein geometry from S3) + dynamic strain/contact capillary blanching.
   - Uses **SCAPIS** ($n=3,526$ in-vivo human $\mu_a, \mu_s'$ `[OP, PMC10704088]`, correcting ex-vivo BioSpec/Jacques' $1.7\times$ blue-green scattering overestimate) and **Weyrich 2006** ($\sigma_{\text{tr}} = [0.5508, 0.9791, 1.5497]\text{ mm}^{-1}$ `[OP]`), baked to transport weights via Monte Carlo LUT / **Aliaga & Jarabo June 2026 $K=3$ mixture** (`[OP, arXiv 2606.27604]`) and verified against **Mitsuba 3 `cuda_ad_spectral`**.
   - Regional CIELAB targets from **Xiao 2017** ($n=960$ `[P]`) and epidermal thicknesses from **PMC12209672 / PMC12747629** (`[OP]`). *(Genital, nipple-areolar, and knuckle chromophore shifts use histological melanocyte/capillary ratios from **PMC5761901 / PMC5685878** `[P]` and are flagged as poorly measured in vivo.)*
2. **Sub-$0.25\text{ mm}$ Micro-Geometry & Dual-Lobe Specular**:
   - **Flament 2015** (`[OP, PMC4337418]`) regional pore statistics ($21\text{–}83\text{ pores/cm}^2$) + **Weiss et al. 2023** (`[OP]`) strain-coupled micro-wrinkle graph + **Biot** compression buckles ($\lambda_1\lambda_2 < 0.544$) + **Schnakenberg** (`[OP]`) friction ridges at up to $16\text{K}$ effective resolution, displaced at render time for features $<0.25\text{ mm}$.
   - Dual-lobe microfacet BSDF: stratum corneum GGX ($n=1.40, F_0=0.028$) with strain-modulated roughness + thin sebum/sweat/mucosal film ($n=1.48, F_0=0.037$).
3. **Eyes, Teeth, Nails & Hair**:
   - **Eyes**: Aspheric dielectric cornea ($n=1.376$) + tear film ($n=1.337/1.482$) + $0.25\text{ mm}$ 3D tear meniscus + **Hammer 1995** (`[OP]`) scattering sclera + **Lam & Baranoski** 2-layer spectral iris.
   - **Teeth**: **Velinov et al. 2018** (`[OP]`) two-layer volumetric enamel ($n=1.631$, two-lobe HG $g_1=0.96, g_2=-0.30$) over dentin ($n=1.54, \mu_s=260\text{ cm}^{-1}$).
   - **Nails**: Curved translucent keratin plate ($n=1.47$, thickness $0.32\text{–}0.60\text{ mm}$ `[SO, Bellinato 2023]`) over vascular bed and scattering lunula.
   - **Hair**: 350K vellus peach-fuzz + 120K terminal 3D curve fibers at **Sci Rep 2017** follicle densities (`[OP, PMC5451466]`), shaded with **Chiang/Marschner + Xia et al. 2020/2023 wave-optics fiber diffraction** (`[P]`).
4. **Reaching the Photograph Bar**:
   - Rendered in **Blender 5.2 Cycles OptiX** (Random Walk Skin SSS + 3D hair curves + OIDN 2.5.1) at enforced camera distance $D \ge 1.8\text{ m}$ ($85\text{–}105\text{ mm}$ lens, **Bryan 2012** `[P]`) under 3 calibrated lighting rigs (Clinical D65, Portrait Rembrandt, Grazing $12^\circ$ Macro), audited side-by-side against real photographs at matched optics.

---

## 6. Which Models Must Be Trained Locally, on What Data, at What Cost, and Which Data Is Actually Obtainable

### 6.1 Locally Trained Models (Trained Offline on RTX 4090 + RTX 3090 Ti)

| # | Model & Architecture | Purpose | Training Data & License | Gate to Ship |
|---|---|---|---|---|
| **M1** | **Per-Bone-Class Auto-Decoder SIREN SDFs** (64-d latent, $3\times 256$ MLP per class) | Continuous cortical bone SDFs for major bones, tarsals, and carpals | **TotalSegmentator CT v2** (1,228 CTs, CC-BY-4.0 `[P]`), **MUG500+** skulls (CC-BY-4.0 `[OP]`), **Zenodo `10.5281/zenodo.8316730`** foot/lower-limb models ($n>20$, CC-BY-4.0 `[OP]`), **SimTK Wrist Collection** (`[OP]`) | Kept per bone class **only** where held-out CT Chamfer beats the analytic parametric bone model (`~3–5 h` training). |
| **M2** | **Paired Skull-to-Skin Implicit Head Model** (Template-free SIREN/MLP conditioned on skull landmarks + sex/age/BMI) | Upgrades Hona-Stephan 25-landmark T-table prior ($3.5\text{ mm}$ floor) to dense continuous facial tissue depth | **CQ500** (491 head CTs, CC-BY-NC-SA) + **TCIA Head-Neck-PET-CT / HNSCC** CTs preserving external facial skin, registered strictly via skull landmarks | Must beat the $3.5\text{ mm}$ Hona-Stephan T-table interpolation on held-out CT faces in M3 (`~2–4 h` training). |
| **M3** | **Spectral Skin Monte Carlo / Aliaga-Jarabo $K=3$ LUT Decoder** ($4\times 64$ MLP `[OP, arXiv 2606.27604]`) | Maps chromophore & thickness fields to multi-lobe SSS transport weights | 500,000 synthetic multi-layer Monte Carlo runs in **Mitsuba 3 `cuda_ad_spectral`** using **SCAPIS** (`[OP]`) + **BioSpec** (`[OP]`) coefficients | CIE $\Delta E_{00} \le 2.0$ vs full Mitsuba 3 spectral reference (`~1.5 h` generation + fit). |
| **M4** | **Character-Specific NDG Residual Deformation-Gradient Network** ($5\times 512$ MLP `[P-x, Nolte 2026]`) | Real-time pose deformation residual over the per-body cage (Milestone M5) | 100% self-supervised on Stage 3/5 quasi-static Stabler Neo-Hookean FEM / VBD solves of our own generated bodies | Mean vertex error $\le 3.5\text{ mm}$ vs exact VBD/FEM across held-out poses (`~1–2 h` per character family). |
| **M5 (Optional)** | **Template-Free Surface Curvature Prior / Bounded High-Pass Skin Detail** | Optional mid-frequency surface prior on `HuMMan`/`CAESAR` scans; optional N-camera low-denoise G-buffer high-pass skin detail | `HuMMan` (open academic) / `CAESAR` ($1,095\text{ EUR}$ WEAR, owner decision); engine G-buffers | Built **without** M5 first; shipped **only** if it wins a blind side-by-side test in M2 without baking light or blurring pores. |

### 6.2 Obtainable vs. Unobtainable / Gated Data (Explicit Audit)
- **Immediately Obtainable Open Data**:
  - **ANSUR II** ($6,068$ adults, 93 measures `[OP-computed]`) & **NHANES DXA** regional fat/lean tables (`[OP]`);
  - **TotalSegmentator CT v2** (1,228 CTs `[P]`), **MUG500+** skulls (`[OP]`), **Zenodo `10.5281/zenodo.8316730`** ($>20$ subjects lower-body/foot bone models `[OP]`), **SimTK Wrist CT Collection** (`[OP]`);
  - **CQ500** & **TCIA Head-Neck CT** collections (open download for paired skull/skin extraction);
  - **HuMMan** minimally clothed $0.2\text{ mm}$ 3D human scans (open academic access for curvature/relief validation);
  - All published biometric, muscle, joint, breast, pelvic/genital, and optical tables in Sections 2–5.
- **Gated, Paid, or Missing Data (Flagged)**:
  1. **CAESAR 3D Scan Database ($\sim 4,400$ scans)**: Available for **$\sim 1,095\text{ EUR}$** via WEAR (`natural_body_surface.md` `[P]`). Buying it is the owner's decision; `HuMMan` covers validation until then.
  2. **NMDID Whole-Body Post-Mortem CTs (`nmdid.unm.edu`)**: Contains $1.0\text{ mm}$ ($0.5\text{ mm}$ overlap) whole-body CTs with hands and feet, but requires institutional email registration + formal committee approval and lacks pre-segmented hand/foot bone masks. Not assumed available for M1–M4.
  3. **Multi-Subject 3D CT Segmentations of the 19 Tubular Hand Bones (MC1–5 + 14 Phalanges)**: No open multi-subject mesh repository exists (only 1-subject `Visible Human 3D` or statistical templates like `OpenHands`). Solved via analytic parametric sweep-surfaces driven by **PMC11436343** (`[OP]`) and **Cureus 2026** (`[OP]`); distal phalanx tuft width tables are a minor gap filled from Visible Human ratios and flagged.
  4. **Trunk & Neck Individual Muscle Volume Tables & Attachment Footprints**: While lower limb (**Ward 2009** `[OP]`), upper limb (**Holzbaur 2007** `[OP]`), and 71 major muscles (**Riem 2025** `[P]`) are measured, deep cervical and intrinsic erector spinae sub-volumes and exact periosteal attachment polygons are estimated from Visible Human 3D / cadaver atlases and flagged.
  5. **3D Genital Surface Scans, Labial Elastography, Fold Profiles & Mucocutaneous In-Vivo Spectroscopy**: Do not exist in open repositories; constructed from clinical 3D MRI/biometric meta-analyses (**Longhurst 2023**, **Ortega-Sanchez 2026**, **Luo 2016**, **Veale 2015**, **Sotos 2012**) and histological pigment/vessel ratios (**PMC5761901**, **PMC5685878**), and flagged as calibrated parameters.

---

## 7. How an Edit Rebuilds Fast, How Two GPUs Are Scheduled, and How the User Sees Everything Live

### 7.1 Salsa-Style Content-Addressed Stage Graph & Two-Regime Per-Body Caching
Every stage S0–S8 declares the exact subset of $\mathbf{z}_{\text{DNA}}$ dials it reads and hashes its outputs quantized to $10\text{ }\mu\text{m}$ (`xxHash3-128`) for early cutoff. Because shared canonical cages are forbidden, interactive speed is achieved by **holding the current character's per-body sparse grids, per-body mechanics cage, and convected UV atlas resident in a persistent GPU worker** under a **Two-Regime Structural Validity Invariant**:
- **Regime A — Metric-Preserving Reuse (Fast Interactive Edits)**:
  When a dial edit modifies fat depot thicknesses $t_{\text{fat}}(\mathbf{x})$, tether depths, breast/genital state, chromophores, or posture, the engine reuses the **current body's own cached mesh and tetrahedral layer** *while* three invariants hold across all elements:
  1. Element Jacobian & distortion: $\det\mathbf{F}_e \in [0.35, 2.50]$ and conformal condition number $\kappa(\mathbf{F}_e) \le 4.5$;
  2. Edge-length drift: $\max_e |\ell_e / \ell_{e,0} - 1| \le 0.35$;
  3. Topological crease/compartment invariance: zero change in active crease topology or prepuce/sex state.
  Under Regime A:
  - **Pigment / Vascular / Sebum Edit**: Re-runs S7 LUT only (`[TARGET-UNMEASURED]` $20\text{–}120\text{ ms}$, bet **$50\text{ ms}$**).
  - **Fat or Tether Dial Edit**: Warm-starts S3 VBD from the current equilibrium without re-running S1/S2/S6 (`[TARGET-UNMEASURED]` $0.25\text{–}2.0\text{ s}$, bet **$0.7\text{ s}$ proxy / $1.8\text{ s}$ full**).
  - **Localized Detail Edit** (face feature, breast volume, genital dial): Re-solves only the local $0.25\text{ mm}$ patch (`[TARGET-UNMEASURED]` $0.4\text{–}1.8\text{ s}$, bet **$0.8\text{ s}$**).
- **Regime B — Per-Body Structural Regeneration**:
  When a large skeletal proportion change, major muscle hypertrophy shift, or state toggle violates any Regime A bound in a segment, that segment re-runs S1/S2/S3/S6 from its implicit fields and updates the per-body cache (`[TARGET-UNMEASURED]` muscle dial $<30\text{ s}$, bet **$11\text{ s}$**; whole body cold build from nothing $<3\text{ min}$, bet **$\sim 55\text{ s}$**).

### 7.2 Dual-GPU + Ryzen 9 9950X3D Scheduling
- **GPU 0 — RTX 4090 (24 GB)**: Interactive geometry solver (persistent Warp sparse grids, VBD/OGC equilibrium, local $0.25\text{ mm}$ narrow-band solvers) and interactive/final **Cycles OptiX** path tracing.
- **GPU 1 — RTX 3090 Ti (24 GB)**: Offline/background model training, $16\text{K}$ Weiss pore/wrinkle & Schnakenberg PDE bakes, background NDG pose-network training, optional N-camera detail passes, and secondary Cycles OptiX render tiles at job boundaries.
- **Ryzen 9 9950X3D**: **CCD0 (96 MB 3D V-Cache)** pinned to Salsa DAG scheduling, BVH/Reeb-graph topology verification, and `meshopt` SIMD compression; **CCD1** runs the Bun server, Conductor WebSocket hub, and disk I/O.

### 7.3 Live Transparent Viewport & Stage Timeline
Over the single Conductor WebSocket (`JSON` stage/metrology telemetry + binary `meshopt` geometry frames tagged by `revision`, latest-wins drop):
1. **Three.js `WebGPURenderer` Live Layer Viewer**: Streams the $350\text{K}\text{–}500\text{K}$ mechanics mesh plus active frustum $0.25\text{ mm}$ detail patches, allowing real-time layer toggling and cross-section slicing across **Bones & Cartilages**, **238 Packed Muscle Labels & Fibers**, **Visceral Cavity**, **Deep Fascia & 3D Hydrostatic Veins**, **dSAT/sSAT Fat Thickness**, **Retinacula Tethers**, and **Skin Strain/Chromophores**.
2. **Progressive Cycles OptiX Stream**: Streams live path-traced frames with visible sample count (`spp`), render time, and active lighting rig.
3. **Clickable Stage Timeline**: Displays every stage S0–S8 with real-time execution durations, cache status (`GREEN` vs `RED`), Regime A/B distortion metrics, and all blocking/diagnostic check numbers.

---

## 8. The Agent's Exact Tool Set, What Each Tool Returns, and Which Checks the Engine Enforces in Code

### 8.1 The Reconciled 14-Tool Set for the In-App LLM Agent ("Bit")
All tools use human-readable names (never raw vertex/tet IDs), default to `detail_level: "CONCISE"` ($<1,500$ tokens), reset camera/lighting render state deterministically on every `look`, and return structured error quadruples `{check_id, cause, location, suggested_fix, valid_example}` on any failure:

| # | Tool Name | Purpose & Inputs | What It Returns |
|---|---|---|---|
| **1** | `brief` | Initialize or update a character from high-level demographic/anthropometric targets (`sex`, `age`, `stature_cm`, `mass_kg` or `bmi`, `body_fat_pct`, `muscularity`, `seed`). | `revision`, compiled `dna_summary`, `mahalanobis_d`, `regime: "A"|"B"`, `stage_timings_ms`, `gate_status`. |
| **2** | `dials` | `get`, `set`, or `list` named anatomical dials across `skeleton.*`, `muscle.*`, `fat.*`, `tethers.*`, `face.*`, `hands.*`, `feet.*`, `breasts.*`, `pelvis.*`, `skin.*`, `hair.*`, `pose.*`. | `revision`, `applied_dials`, `coupled_dials`, `regime_triggered`, `gate_status`, `violations`. |
| **3** | `sweep` | Sweep one named dial across $N$ values ($N \le 6$) and produce a single labeled contact sheet + metric curve. | `contact_sheet_uri`, per-value `metrics_table` (relief retention, curvature, volume, gate status). |
| **4** | `measure` | Compute named anthropometric tape measurements, organ volumes, tissue mass balance, relief retention ratios, and CIELAB readings against published bands. | `measurements` with `{value, unit, norm_mean, norm_sd, z_score, band_status}`, `blocking_gates`, `diagnostics`. |
| **5** | `look` | Render a deterministic, labeled multi-view comparison sheet (`front`, `three_quarter`, `profile`, `back`, or regional macro crop) under one of the 3 calibrated lighting rigs (`clinical_d65`, `portrait_rembrandt`, `grazing_12deg`), always resetting camera & exposure state. | `sheet_uri`, `camera_facts` (`focal_mm`, `distance_m`, `spp`), `cielab_patches`, `render_time_ms`. |
| **6** | `inspect` | Isolate a body region or slice plane and peel layers (`bones`, `cartilage`, `muscles_packed`, `viscera`, `fascia_veins`, `fat_dsat_ssat`, `tethers`, `skin_strain`, `hair`). | `layer_sheet_uri`, regional thickness/strain summary, active muscle/bone names in frustum. |
| **7** | `compare_reference` | Compare the current build side-by-side against the read-only validation reference set (`HuMMan`/`CAESAR` scan curvature PSD & fold profiles, `CQ500`/`TCIA` skull-to-skin profiles, or calibrated Fitzpatrick photographs). | `comparison_sheet_uri`, `curvature_psd_divergence`, `fold_profile_rms_mm`, `cielab_delta_e00`. |
| **8** | `diff` | Compare two snapshots/revisions geometrically and parametrically. | `changed_dials`, `max_displacement_mm`, `mean_displacement_mm`, `heatmap_sheet_uri`, `volume_deltas_cm3`. |
| **9** | `snapshot` | Save a named immutable checkpoint of the current DNA and cached grids. | `snapshot_id`, `revision`, `timestamp`. |
| **10** | `branch` | Fork a parallel exploration branch from any snapshot. | `branch_name`, `base_snapshot_id`. |
| **11** | `restore` | Roll back immediately to a previous snapshot or branch. | `restored_revision`, `active_branch`. |
| **12** | `status` | Inspect the Salsa stage graph (S0–S8), cache hit/miss state, GPU VRAM residency on 4090 & 3090 Ti, and Regime A distortion bounds. | `stages: Record<S0..S8, {state, duration_ms, vram_mb, hash}>`, `cage_distortion: {min_det_F, max_kappa}`. |
| **13** | `script` | Execute a bounded, sandboxed batch loop of `dials`/`measure`/`look` calls for automated calibration sweeps without round-trip LLM latency. | `steps_executed`, `summary_table`, `final_revision`, `sheet_uris`. |
| **14** | `stop` | Abort an in-flight heavy bake, render, or sweep cleanly at the next kernel boundary. | `stopped_stage`, `clean_rollback_revision`. |

### 8.2 Which Checks Block From Day One vs. Which Report as Diagnostics
Bit (the LLM agent) can never mark a failed blocking gate as passed:

#### A. Day-One Blocking Gates (Enforced in Code from M1 — Measured or Topological Invariants Only)
1. **Age Gate**: `age_years >= 18` enforced at S0 entry.
2. **Watertight Manifold & Element Integrity**: $0$ boundary edges, $0$ non-manifold vertices/edges, $0$ outer-skin triangle self-intersections, and minimum tetrahedral Jacobian $\min_e \det\mathbf{F}_e > 0.05$.
3. **Zero Layer Interpenetration**: Bone-through-muscle $= 0$, bone-through-skin $= 0$, muscle-through-skin $= 0$, tooth-through-lip $= 0$, cornea-through-eyelid $= 0$.
4. **Reeb-Graph Digit Count**: Exact Morse/Reeb homology count of $5$ distal rays per hand and $5$ per foot.
5. **Physical Volume & Mass Conservation**: Muscle compartment and fat layer volumes within $\pm 2.0\%$ of target volume after equilibrium solve; total tissue mass $\sum_k \rho_k V_k$ within $\pm 3.0\%$ of target body mass $M$; zero-gravity unloading residual $\le 0.5\text{ mm}$.
6. **Directly Measured Population & Optical Bounds**: ANSUR II Mahalanobis $D_M \le 3.5\,\sigma$ (unless explicitly unlocked for extreme body types); Hona-Stephan 25 facial depths above the $3.5\text{ mm}$ floor and within $\pm 3.0\,\text{SD}$; D65 skin CIELAB within **Xiao 2017** (`[P]`) $\text{mean} \pm 2.5\,\text{SD}$ per site; portrait camera distance $D \ge 1.5\text{ m}$ and $f \ge 70\text{ mm}$ (**Bryan 2012** `[P]`).

#### B. Diagnostic Telemetry (Reported on Every Build; Promoted to Gates Only After Scan Calibration in M1/M2)
1. **Harmonic Relief Retention Ratio**: Measured $A_{\text{skin}}(\lambda)/A_{\text{fascia}}(\lambda)$ compared against the flat-layer harmonic prediction $\cosh(2\pi t_{\text{fat}}/\lambda)^{-1}$ `[D]`.
2. **Surface Curvature & Spectral Bands**: Mean curvature $H$ and Gaussian curvature $K$ distributions, Laplace-Beltrami power spectral density $\text{PSD}_H(\lambda)$ over $\lambda \in [5, 150]\text{ mm}$, and retinacula fold curvature $\kappa_{\min}$, reported alongside the empirical bands measured from `HuMMan` / `CAESAR` scans.

---

## 9. The Measurable Acceptance Bar for Each Quality Dimension, and How It Compares to the Best Existing Systems

Every acceptance bar below tests an **emergent outcome that can genuinely fail**, never a directly set dial:

1. **Skeletal Prediction (Held-Out CT Test)**: On held-out test subjects from `TotalSegmentator CT v2` and `Zenodo 8316730`, bones predicted from overall bone length + sex must achieve Chamfer distance $\le 1.8\text{ mm}$ ($HD_{95} \le 3.5\text{ mm}$) and beat the analytic parametric baseline on every bone class where an auto-decoder is kept.
2. **Emergent Body Girths & Mass Balance**: Driven *only* by $(H, M, \text{sex}, \text{age}, \text{BF}\%)$ with zero per-segment girth tweaks, the emergent skin surface after S2 muscle packing and S3 fat/skin equilibrium must match the 93 **ANSUR II** conditional tape expectations within $\le 1.5\,\text{SD}$ across chest, waist, hip, thigh, calf, upper arm, and forearm, with total tissue mass within $3\%$ of $M$.
3. **Natural Surface Fairness (Lean & Soft Versions of the Same Person)**:
   - On both a lean ($\text{BF}\% = 10\text{–}12\%$) and a soft ($\text{BF}\% = 28\text{–}32\%$) build of the same skeleton, the surface mean-curvature spectrum $\text{PSD}_H(\lambda)$ must fall inside the $5\text{th–}95\text{th}$ percentile band of real `HuMMan`/`CAESAR` scans at matched BMI—showing visible rectus/semilunar/clavicular/iliac definition on the lean build and smooth depot rounding with preserved tethered folds (IMF, infragluteal, inguinal, umbilicus) on the soft build, with zero inter-muscle ruts or mesh shards.
4. **Emergent Face Prediction (Held-Out CT Skull Test)**: On held-out `CQ500` / `TCIA` head CTs preserving the face, neutral facial surface prediction from the skull + $(\text{sex}, \text{age}, \text{BMI})$ must achieve point-to-surface MAE $< 3.5\text{ mm}$ (T-table baseline) and $< 2.2\text{ mm}$ with the trained paired CT model.
5. **Skin & Photographic Side-by-Side**:
   - Site CIELAB within **Xiao 2017** $\text{mean} \pm 2.0\,\text{SD}$; reduced transport coefficient within $10\%$ of **Weyrich 2006** $[0.5508, 0.9791, 1.5497]\text{ mm}^{-1}$ and **SCAPIS** (`[OP]`) in-vivo curves; pore density/area within **Flament 2015** (`[OP]`) $\pm 1.5\,\text{SD}$.
   - **Final Visual Bar**: Blind side-by-side comparison of forearm, back, torso, face, hands, breasts, and pelvis renders against real photographs at matched focal length ($85\text{–}105\text{ mm}$) and lighting rigs. Nothing is called complete without passing visual side-by-sides.
6. **Honest Comparison to Existing Systems**:
   - **Where we lead every existing system**: Complete inside-out anatomical human (206 bones, cartilages, visceral cavity, 238 compartment-packed muscles, two-compartment fat, 3D hydrostatic veins, retinacula tethers, loaded feet, full internal/external female & male genitalia with hemodynamic erection and OGC mucosal contact, biophysical SCAPIS spectral skin), zero templates, running locally on one PC and driven live by an LLM agent. No academic, commercial, or VFX system has this combination.
   - **Where top film systems still beat us**: Multi-camera 4D light-stage capture pipelines (Disney Medusa, Weta, MetaHuman Animator with actor FACS scan rigs) will still beat this engine on **close-up dynamic facial acting in motion** and **exact pore-for-pore likeness of a specific living actor**, because they replay ground-truth 4D optical capture rather than predicting facial tissue mechanics from the skull up.

---

## 10. The Order to Build It In, and the First Experiments That Could Prove the Design Wrong

Live view, the clickable stage timeline, and the agent tool spine (`brief`, `dials`, `sweep`, `measure`, `look`, `inspect`, `compare_reference`, `diff`, `snapshot`, `status`) are built in **M0/M1**, so Bit drives and audits every milestone from the start.

### Milestone M0 (Day 1 — Hardware Benchmarks & Tool/Viewer Spine)
- **What we build & measure on RTX 4090 + RTX 3090 Ti + 9950X3D**:
  1. Benchmark Warp sparse narrow-band marching cubes/dual contouring at $256^3\text{–}1024^3$, Warp CUDA-graph VBD + OGC at $350\text{K}\text{–}500\text{K}$ vertices, multi-label Voronoi Newton packing, `meshopt` WebSocket streaming latency into `WebGPURenderer`, and a single Cycles OptiX $1024^2$ & $2048^2$ Random Walk SSS + hair frame.
  2. Replace all `[TARGET-UNMEASURED]` tags with measured workstation numbers.
  3. Bring up the Conductor WebSocket viewer, stage timeline, and the 14 agent tools.

### Milestone M1 (Make-or-Break Falsification Test — The Torso Alone Through S1, S2 & S3)
- **What we build**: Thoracic/lumbar spine, rib cage, pelvis, visceral cavity $\Omega_{\text{visc}}$, trunk muscles packed via 3-layer multi-label Voronoi level sets (S2), Conformal Willmore fascia $\Gamma_{\text{fascia}}$, dSAT/sSAT fat field $t_{\text{fat}}(\mathbf{x})$, retinacula cutis tethers (linea alba, semilunar, inguinal, IMF, iliac), and the tensioned skin membrane equilibrium (S3) across **three builds of the same skeleton** ($\text{BF}\% = 10\%, 20\%, 32\%$).
- **Kill Test**: Compare the resulting torso surfaces against `HuMMan`/`CAESAR` torso scans using `compare_reference` and `look` under the $12^\circ$ grazing light rig. **If inter-muscle lumps print through at $20\%$ or bony/muscular landmarks wash out into a blob at $10\%$, the S2/S3 surface mechanics formulation is wrong and everything stops until fixed.**

### Milestone M2 (Whole-Body Surface + Biophysical Appearance + 3-Way Detail Gate)
- **What we build**: Extend S1–S3 to the full appendicular skeleton and all 238 muscles, add 3D hydrostatic superficial veins and zero-$g$ unloaded breasts/buttocks, build S6 per-body field-aligned remesh + convected cone UVs, and build S7 SCAPIS spectral skin, Flament/Weiss micro-geometry, and Sci Rep 2017 vellus hair.
- **Kill Test & 3-Way Generative Gate**:
  1. Side-by-side forearm, back, and torso patch comparison against calibrated photographs under all 3 lighting rigs.
  2. Run the blind 3-way test: **Physics Alone** vs. **N-Camera Low-Denoise G-Buffer High-Pass Residual** vs. **Synthetic-Trained UV High-Pass Detail**. Physics Alone wins by default unless a generative pass measurably improves macro realism under rotating light without baking shadows or blurring pores.

### Milestone M3 (Craniofacial Complex & Paired CT Head Experiment)
- **What we build**: S4 skull, laryngotracheal scaffold, Hona-Stephan T-table depth field, $0.25\text{ mm}$ eyelids/tear meniscus/eyes, Ferrario lips, nasal/auricular cartilages, 32 Velinov teeth + tongue, and mimetic muscle FEM.
- **Experiment & Kill Test**: Train the M2 paired skull-to-skin implicit model on `CQ500` / `TCIA` head-and-neck CTs preserving the face. Keep it only if it beats the $3.5\text{ mm}$ T-table prior on held-out CTs. Audit neutral and expressive faces side-by-side against portrait photographs at $85\text{ mm}$.

### Milestone M4 (Hands, Loaded Feet & Complete Female/Male Genitalia at $0.25\text{ mm}$)
- **What we build**: S5 27-bone hands (A1–A5 pulleys, dorsal veins/blanching, nails, Schnakenberg ridges), 26-bone loaded feet (Zenodo CT tarsals, navicular drop, plantar windlass, 11-site plantar pad), and continuous $0.25\text{ mm}$ pelvic floor + female (clitoral complex, vestibular bulbs, labia minora/majora with OGC folding, Luo H-lumen vaginal canal) and male (corpora, HGO tunica pressure-driven erection, foreskin, zero-$g$ unloaded scrotum/dartos/testes) anatomy.
- **Kill Test**: Fist closure ($0\text{ mm}$ bowstringing), standing foot load footprint, hip abduction $-10^\circ\to +60^\circ$ ($0$ labial self-intersections), and erectile pressure ramp $0.5\to 13.3\text{ kPa}$ ($0$ element inversions).

### Milestone M5 (Motion, Pose-Space NDG Bake & Full System Sign-Off)
- **What we build**: S8 dynamic VBD pose solver + self-supervised character-specific NDG residual deformation-gradient network + Jin ballistic jiggle springs.

---

## 11. The Top Risks, What We Are Least Sure Of, and Where Evidence Is Missing

1. **Surface Mechanics Without a Template (Risk #1 — Highest Uncertainty)**: Every published biomechanical human surface solver (**Saito 2015**, **SOMA**, **RLMuscle 2026**) started from a pre-sculpted artist template (Zygote / Skinned SMPL). Growing a natural outer surface purely from CT-derived bones + multi-label Voronoi muscle packing + Willmore fascia + prismatic fat + tensioned skin has never been proven end-to-end in literature. Milestone M1 tests this immediately on the torso before anything else is built.
2. **Stiffness Conditioning & Adaptive $0.25\text{ mm}$ Patch Coupling (Risk #2)**: Coupling the $350\text{K}\text{–}500\text{K}$ global mechanics cage to $0.25\text{ mm}$ local narrow-band grids across thin mucosal folds (labia minora, prepuce, eyelids) under a $1,000:1$ stiffness range between fat ($3\text{ kPa}$) and epidermis/tendon ($4\text{–}485\text{ MPa}$) can cause slow VBD convergence or boundary seams if domain-decomposition Dirichlet/Neumann handshakes are not carefully damped.
3. **Faces in Motion vs. Film Capture (Risk #3)**: Even with paired head-and-neck CT depth training (`CQ500`/`TCIA`) and $0.25\text{ mm}$ procedural features, predicting subtle nasolabial, periorbital, and lip-corner compressions purely from mimetic muscle FEM (where only zygomaticus major and frontalis have complete in-vivo 3D dynamic measurements `[OP]`) is the most likely place to trail 4D scan-based film rigs.
4. **Unmeasured Rebuild & Render Speeds (Risk #4)**: All S1–S8 timings are unmeasured targets until M0 runs on the physical RTX 4090 + 3090 Ti + 9950X3D. In particular, per-body field-aligned quad remeshing (S6) and $2048^2$ Cycles path tracing with 470K 3D hair curves + Random Walk SSS may require aggressive caching and hair LOD culling during interactive work.
5. **Explicit Summary of Missing Empirical Evidence in Literature (Flagged in Code)**:
   - **Trunk, neck, and intrinsic mimetic muscle volumes & exact periosteal attachment polygons**: Partially absent from open MRI tables; estimated from Visible Human 3D / cadaver atlases.
   - **Retinacula cutis fold cross-sectional profiles & N/mm spring stiffnesses outside the forehead**: Unmeasured; calibrated against `HuMMan`/`CAESAR` scan folds in M1.
   - **Distal phalanx apical tuft morphometry tables**: Minor gap in open hand CT tables; filled from Visible Human ratios.
   - **In-vivo stress-strain curves of labia minora / clitoral hood and in-vivo integrating-sphere $(\mu_a, \mu_s')$ of genital, areolar, vermilion, and knuckle skin**: Absent from open literature; transferred from vestibular/oral mucosa mechanics and histological melanocyte/capillary density ratios (**PMC5761901**, **PMC5685878** `[P]`).
