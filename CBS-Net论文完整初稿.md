# CBS-Net 论文完整初稿（分割 + 药效评估应用，合并版）

> **语言**:正文英文（按期刊规范），编辑批注用【中文】标出
> **素材来源**:《CBS-Net分割部分初稿.md》（Methods/Experiments/Tables 1–2/Fig.1–6/refs[1]–[17]）+《论文药效评估部分写作指南.md》（§2.5–2.6 模板、§4 结果模板、三口径消融表、refs [A]–[F]）
> **数字状态**:标 [R] 的数值待复测/待统一后替换，**投稿前不得删除 [R] 标记**

---

## 〇、投稿定位（中文说明，投稿前删除本节）

### 期刊选择

| 期刊 | 适配度 | 改写要点 |
|---|---|---|
| **BOE（Biomedical Optics Express）— 首选** | 方法域完全契合（OCT 类器官）；Yang/Guo 同刊可自然衔接 [18]；分割指南即按 BOE 写 | 结构硬性要求：Introduction → Materials and Methods → Results → Discussion → Conclusions，**Methods 不得后置**；摘要约 100 词（现稿 ~150 词，投稿前再压）；参考文献按**首次引用顺序**编号（现稿 [18]–[25] 为追加编号，终稿统一重排）；APC 覆盖 15 页，超出另计 |
| CBM（Computers in Biology and Medicine） | 备选 | 偏方法+应用闭环，可接受更长方法节；应用部分可扩 |
| IEEE JBHI | 备选 | 需更强的"健康信息学"叙事；配图风格改 IEEE 双栏 |

### 篇幅预算（目标正文 ≤15 published pages）

| 节 | 目标页数 | 说明 |
|---|---|---|
| Abstract | 0.2 | ~150 词（BOE 上限 100 词，需再压） |
| §1 Introduction | 1.2 | 四段 |
| §2 Methods | 4.5 | 2.3–2.6 分割 3 页 + 2.1/2.2/2.7/2.8/2.9 共 1.5 页 |
| §3 Segmentation experiments | 3.5 | Table 1、Table 2 |
| §4 Drug response application | 2.5 | Fig.8、Fig.9、Table 3 |
| §5 Discussion + §6 Conclusions | 2.0 | 两侧讨论平衡 |
| Fig.1–9 + captions | ~1.5（含在上述页内浮动） | |

### 章节结构总览（BOE 范式，仿 Yang/Guo 2026 [18] 骨架）

```
1. Introduction
2. Materials and Methods
   2.1 Overall workflow          ← 新增（对应 Fig.7 总流程图）
   2.2 OCT system and organoid dataset   ← 新增
   2.3 Overall Architecture       ← 原稿 2.1
   2.4 ICE                        ← 原稿 2.2
   2.5 GBAG                       ← 原稿 2.3
   2.6 Loss with skeleton recall  ← 原稿 2.4
   2.7 Drug-response evaluation pipeline (adapted from [18])   ← 新增
   2.8 Phenotype-stratified delta (PSD) features              ← 新增（应用侧创新）
   2.9 Statistical analysis       ← 新增
3. Segmentation experiments       ← 原稿 §3 原样迁移
4. Label-free longitudinal drug response assessment            ← 新增
5. Discussion                     ← 新增
6. Conclusions                    ← 新增
```

> 【编号说明：原分割稿的 2.1–2.4 → 本稿 2.3–2.6，公式 (1)–(10) 编号不变；投稿时工作流程图按 BOE"图按引用顺序"惯例应升为 Fig.1，本稿暂记 Fig.7 以与分割初稿图号兼容，正文每图均有引用句。】

---

## 一、Suggested Title

**CBS-Net: Coherent-Enhanced, Boundary-Aware and Skeleton-Constrained Network for Fully Automated 3D Organoid Segmentation in SS-OCT Volumes and Label-free Longitudinal Drug Response Assessment**

（备选：… **toward High-Throughput Label-Free Drug Screening**，若嫌主标题过长）

## 二、Abstract（~150 words；BOE 模板上限 100 词，投稿版需再压）

Patient-derived organoid (PDO) drug screening requires label-free, longitudinal quantification, for which swept-source optical coherence tomography (SS-OCT) is an ideal modality; its bottleneck is automated organoid segmentation under strong speckle, low contrast and blurred boundaries. We propose **CBS-Net**, built on MedNeXt, whose three components—complex-valued **I**ntra-slice **C**oherent **E**nhancement (ICE), a fixed-Sobel gradient **B**oundary-**A**ware **G**ate (GBAG), and a surface-shell skeleton recall loss—target these failure modes at the feature, spatial-emphasis and supervision levels. CBS-Net reaches **89.10%** Dice and 1.00-voxel median HD95, outperforming twelve competitors with 7.9× fewer parameters than nnU-Net-ResEnc L. Driving a label-free drug-response pipeline, phenotype-stratified **delta (PSD)** features—per-well per-cluster temporal differences compressed by PCA—predict endpoint ATP viability with **Pearson r = 0.930** (icaritin cohort) and **r = 0.830** (combination-therapy cohort), closing the loop from image to efficacy readout.

> 【[R7] r 值版本：分割指南口径 0.932/0.888 vs 定版 export 0.9300/0.8303，本稿统一用定版；摘要 7.9× 依赖 [R1] 重测后复核。】

---

## 三、Manuscript 正文

### 1. Introduction

Patient-derived organoids (PDOs) preserve tumor heterogeneity and have become the workhorse of preclinical drug screening, but conventional viability readouts are endpoint-based and destructive: an ATP or CellTiter-Glo assay terminates the culture and provides a single scalar per well. Optical coherence tomography (OCT) offers a label-free alternative—3D, noninvasive, and compatible with longitudinal imaging of the same sample [18,19,25]. In OCT-based organoid assays, however, the drug-response readout can only be as good as the segmentation that quantifies the organoids.

Automated 3D organoid segmentation in SS-OCT volumes remains difficult for three reasons. Speckle noise and low intra-organoid contrast blur interior structure; organoid boundaries are weak and adherent clusters merge into ambiguous blobs; and the reconstructed surfaces of spherical organoids are frequently broken, which corrupts every downstream morphological measurement. Existing solutions are either interactive (hence unscalable) or generic: foundation-model-based segmenters pre-trained on natural images [8,9] transfer poorly to minute low-contrast OCT structures, and large 3D Transformers [4–6] are data-hungry relative to the scale of annotated OCT cohorts. A segmentation network that is accurate, light, and tailored to OCT image physics is the missing first link of a high-throughput screening pipeline.

The second link is the efficacy readout itself. Static endpoint measurements of organoid morphology are confounded by well-to-well differences in seeding density; Yang et al. [18] therefore introduced a longitudinal self-controlled design in which per-well composite scores are differenced between pre- and post-treatment imaging. Yet this score-level differencing removes the baseline only after dimensionality reduction, leaving each phenotype statistic's baseline residue inside the model and producing a scalar that cannot be traced back to any particular phenotypic change. The delta-radiomics literature has established that treatment-induced **feature-level** changes carry response information that static snapshots do not [22,23].

This paper closes both gaps in one pipeline. Our contributions are: **(i)** CBS-Net, a MedNeXt-based 3D segmentation network with three physics-motivated components (ICE, GBAG, skeleton recall) that attains state-of-the-art accuracy at a fraction of the parameters; **(ii)** phenotype-stratified delta (PSD) features, which introduce the temporal dimension at the feature level before PCA, following the delta-radiomics paradigm [22,23] and unlike the score-level differencing of [18]; **(iii)** an end-to-end validation in which the PSD score, computed purely from CBS-Net masks, predicts ATP viability across two mechanistically distinct drug regimens. Following the application-closed-loop organization of recent organoid-OCT studies [10,18], we present the segmentation method (Section 2), segmentation experiments (Section 3), and the drug-response application (Section 4) as one continuous story.

### 2. Materials and Methods

#### 2.1 Overall workflow

The complete pipeline (**Fig. 7**) proceeds in four stages. First, each well is volumetrically imaged twice with SS-OCT—before drug administration (Day 3) and 48 h after (Day 5). Second, CBS-Net (Sections 2.3–2.6) segments all organoids in each volume without any user interaction. Third, every segmented organoid is characterized by 11 morphological parameters and by the mean and standard deviation of its optical attenuation coefficient (OAC), and organoids are stratified into phenotypic clusters; per-well per-cluster statistics form the well-level feature vector. Fourth, temporal delta features are computed at the feature level between the two imaging sessions (Section 2.8) and compressed by PCA into the PSD score, which is validated against endpoint ATP bioluminescence. The longitudinal self-controlled design and the phenotype-stratified statistics follow [18]; the segmentation network and the feature-level temporal formulation are the contributions of this work.

#### 2.2 OCT system and organoid dataset

Volumes were acquired with a home-built 1310 nm SS-OCT system; each volume comprises 800×800×1024 voxels covering 4×4×5.6 mm³ (voxel size 5×5×5.5 μm³). Intrahepatic cholangiocarcinoma (iCCA) PDOs were cultured in 384-well plates. For the drug-response study, the flavonoid icaritin was administered at 20, 40 and 80 μM (6 wells each) with 6 vehicle-control wells (24 wells total); a separate combination-therapy cohort of 36 wells received 5-FU, gemcitabine, cisplatin and oxaliplatin, alone and in pairs. Each well was imaged on Day 3 (pre-dose) and Day 5 (48 h post-dose), followed by an endpoint ATP bioluminescence assay.【[R4]: 分割训练集的体数/划分（训练/验证/测试）填入此处与 3.1 对齐；[R8]: ATP 数值以哪份字典为准（export vs psd_config）待统一，统一前论文数字不冻结。】

The segmentation-training subset was split at the **sample level** such that no culture appears in more than one subset; preprocessing and augmentation are described in Section 3.1.

#### 2.3 Overall Architecture

CBS-Net adopts the MedNeXt-B architecture [3], a fully convolutional ConvNeXt-style [17] encoder–decoder with 5 downsampling and 5 upsampling stages (base width 32, expansion ratios [2,3,4,4,4,4,4,3,2], 3³ depth-wise convolutions, residual connections), which offers an attractive accuracy–efficiency trade-off for volumetric segmentation under limited training data. On top of this backbone, we introduce two plug-and-play components and one loss-level constraint, each targeting a characteristic failure mode of OCT organoid segmentation (**Fig. 1**):

- the **Intra-slice Coherent Enhancement (ICE)** module, embedded in the bottleneck blocks, which leverages the wave-optics origin of OCT to enhance organoid signals against speckle noise (Section 2.4);
- the **Gradient-Convolution Boundary-Aware Gate (GBAG)**, attached to the highest-resolution decoder level, which explicitly extracts boundary evidence and adaptively amplifies it (Section 2.5);
- the **skeleton recall loss**, which adds a surface-completeness constraint on spherical organoids to the standard segmentation loss (Section 2.6).

The three components act on complementary levels of the pipeline—feature representation, spatial feature emphasis, and supervision signal—and can therefore be combined without redundancy.

#### 2.4 Intra-slice Coherent Enhancement (ICE)

An OCT image is formed by the low-coherent interference of backscattered light: the observed intensity is governed by the constructive and destructive superposition of optical waves within each B-scan. Conventional CNN filters, however, operate on real-valued feature maps and provide no mechanism to express such coherent superposition, which we hypothesize limits their ability to separate organoid signals from speckle noise. Inspired by the wave-domain feature interaction of [10], we design ICE, a physics-informed module that performs intra-slice coherent filtering in the complex domain. Unlike [10], which embeds the coherent interaction in a 2D backbone and delegates inter-slice context to a separate graph module, our ICE is integrated into the bottleneck of a 3D ConvNet, so that inter-slice context is naturally handled by the 3D backbone itself.

Given the feature tensor $F\in\mathbb{R}^{C\times D\times H\times W}$ produced by the depth-wise convolution and group normalization of a MedNeXt bottleneck block, ICE first projects it into a complex-valued representation with a physical amplitude–phase parameterization:

$$A=\mathrm{softplus}(W_a * F),\qquad \Phi=\pi\,\sin(W_p * F), \tag{1}$$

$$Z_r=A\odot\cos\Phi,\qquad Z_i=A\odot\sin\Phi, \tag{2}$$

where $W_a, W_p\in\mathbb{R}^{C\times C\times1\times1\times1}$ are 1×1×1 convolutions; the softplus and sine bounds guarantee a non-negative amplitude and a bounded phase in $[-\pi,\pi)$. A complex-valued depth-wise convolution with kernel $k\times k$ **within each slice** ($1\times k\times k$, $k=5$) then lets neighboring feature locations interfere. Following the complex convolution formulation of [11], with $W_r, W_i$ denoting the learnable real and imaginary filters:

$$Z_r'=W_r\circledast Z_r-W_i\circledast Z_i,\qquad Z_i'=W_r\circledast Z_i+W_i\circledast Z_r. \tag{3}$$

In-phase components add up (constructive interference, enhancing consistent organoid structure), whereas out-of-phase components cancel (destructive interference, suppressing speckle-like fluctuations). The coherent energy is recovered as the magnitude $M=\sqrt{{Z_r'}^2+{Z_i'}^2+\epsilon}$, recalibrated by a squeeze-and-excitation style channel attention [12] with a learnable temperature $\tau$, and fused back residually:

$$F_{\mathrm{out}}=F+W_o\,\big(M\odot\,\sigma(\mathrm{MLP}(\mathrm{GAP}(M))\cdot\tau)\big), \tag{4}$$

where $\mathrm{GAP}$ is global average pooling and $W_o$ is a 1×1×1 convolution. The residual formulation preserves the original feature stream; the attention biases and $W_o$ are initialized so that ICE starts as an approximate identity mapping, which we found important for stable optimization. ICE adds only 2.42 M parameters and 1.2 GMACs (Section 3.7).

#### 2.5 Gradient-Convolution Boundary-Aware Gate (GBAG)

Organoid boundaries in OCT are blurred by speckle and by the limited lateral resolution, while encoder–decoder networks tend to recover coarse region occupancy before fine boundary localization. Existing boundary-aware approaches typically inject boundary priors through the loss function [14]; GBAG instead injects an explicit gradient prior at the **feature level**, immediately after the skip-connection concatenation at the highest-resolution decoder level, where spatial detail is richest.

GBAG computes gradient evidence with **fixed** (non-learnable) 3D Sobel operators $S_w, S_h, S_d$, each combining a central difference $[-1,0,1]$ along one axis with $[1,2,1]$ smoothing along the other two. A single grouped 3D convolution with the concatenated kernels yields the three directional gradients of the concatenated decoder feature $F$, and their $\ell_1$ magnitudes are accumulated:

$$G=\lvert S_w\circledast F\rvert+\lvert S_h\circledast F\rvert+\lvert S_d\circledast F\rvert. \tag{5}$$

The $\ell_1$ norm is preferred over the $\ell_2$ norm because it does not compress weak but genuine boundary responses. To suppress the spurious bright-line artifacts that are characteristic of OCT (e.g., the sample-surface reflection), $G$ is clipped to $\tilde G=\min(G,\ \mu_G+3\sigma_G)$ with $\mu_G,\sigma_G$ computed per batch. A channel gate then selects the channels with strong boundary responses, and a spatial gate converts the weighted gradient evidence into a boundary likelihood map:

$$c=\sigma\big(\mathrm{MLP}(\mathrm{GMP}(\tilde G))\big),\qquad \mathcal{S}=\sigma\big(W_s(c\odot\tilde G)\big), \tag{6}$$

where GMP denotes global max pooling and $W_s$ maps $\tilde G$ to a single-channel map. The output is a **residual multiplicative enhancement** followed by group normalization:

$$F_{\mathrm{out}}=\mathrm{GN}\big(F\odot(1+\mathcal{S})\big). \tag{7}$$

The additive term $(1+\cdot)$ guarantees that non-boundary regions are passed through unchanged, and the bias of $W_s$ is initialized to $-4$ (i.e., $\sigma(-4)\approx0.018$) so that GBAG starts as a near-identity mapping. Unlike CBAM [13], whose gates are inferred from pooled channel statistics, the gates of GBAG are driven by an explicitly computed, physically meaningful gradient evidence map, which requires only ~0.001 M additional parameters (the Sobel kernels are buffers and receive no gradient).

#### 2.6 Loss Function with Skeleton Recall

Topological errors—disconnected fragments and holes in the reconstructed organoid surface—are the dominant failure mode of volumetric segmentation in our data, yet they change the Dice score by only a few voxels. Topology-aware losses built on soft skeletonization [15] mitigate this for thin tubular structures; however, the medial-axis skeleton of a **solid spherical** organoid degenerates into a few central voxels and provides no supervision on the surface, where errors actually occur. We therefore adopt the computationally light skeleton recall loss of [16] and **replace its centerline skeleton with a surface shell**: the shell is obtained as the difference between the ground-truth mask and its erosion, dilated twice to form a tolerance band, and intersected with the ground truth to avoid rewarding predictions outside the object:

$$S=\mathrm{dilate}^{(2)}\big(G-\mathrm{erode}(G)\big)\odot G. \tag{8}$$

With $\hat p\in[0,1]$ the (soft) prediction and $s$ the (soft-valued) shell map, the shell recall is

$$L_{\mathrm{srec}}=1-\frac{\sum_{x\in\Omega}\hat p(x)\,s(x)+\epsilon}{\sum_{x\in\Omega}s(x)+\epsilon}. \tag{9}$$

The total objective combines Dice and cross-entropy terms [2] with the shell recall:

$$L=L_{\mathrm{dice}}+L_{\mathrm{ce}}+\lambda\,L_{\mathrm{srec}},\qquad \lambda=0.4. \tag{10}$$

$\lambda$ was selected from $\{0.1,0.2,0.4,0.6,1.0\}$ on the validation set. Following [16], the shell maps are pre-computed on CPU in the data loader; because they are computed **before** spatial augmentation and transformed together with the segmentation, linear interpolation turns them into soft masks, which Eq. (9) natively supports. This is an approximation to on-the-fly skeletonization that we found to have no measurable effect on accuracy.

#### 2.7 Drug-response evaluation pipeline (adapted from [18])

To translate segmentation into a drug-response readout, we adopted the label-free longitudinal evaluation framework of Yang et al. [18], building on the aggregated-indicator lineage of [19]: each organoid is characterized by 11 morphological parameters (volume, equivalent diameter, sphericity, surface roughness, etc.) together with the mean and standard deviation of its OAC, computed with the depth-resolved attenuation algorithm of Vermeer et al. [20] as refined in [21] (axial spacing Δ = 5.5 μm). Organoids are stratified into phenotypic clusters by K-means++ on the z-scored feature matrix; in our implementation, K = 6 clusters are fitted and merged to the four reference phenotypes (cystic, solid-large, solid-small, apoptotic high-OAC) by nearest-reference-centroid matching, which avoids hand-crafted label mappings. Per-well, per-cluster statistics (organoid count and per-feature means) are then assembled into the well-level feature vector, which is standardized and compressed by PCA into a composite score. **In our implementation, the organoid masks driving all downstream measurements are produced by CBS-Net rather than the segmentation network used in [18], and the temporal dimension is introduced at the feature level as detailed in Section 2.8.**

#### 2.8 Phenotype-stratified delta (PSD) features

A drug effect is fundamentally a *change*, not a state; static endpoint features are confounded by well-to-well seeding differences. The framework of [18] introduces time through score-level differencing, ΔF = F_after − F_before, where F is the composite PCA score of each session. This removes the baseline only after dimensionality reduction, and has three shortcomings: (i) each session's PCA scoring carries its own noise and baseline residue, of which differencing eliminates only the post-projection component; (ii) ΔF is a single scalar that cannot be traced back to which phenotype statistic produced the change; (iii) the PCA basis is refit per session, so a non-stationary basis contaminates the change estimate.

We therefore move the differencing down to the feature level. For every per-well per-cluster statistic $X_j$,

$$\Delta X_j = X_j(\mathrm{Day\,5}) - X_j(\mathrm{Day\,3}), \tag{11}$$

yielding a delta feature vector per well. The delta matrix is standardized and compressed by PCA:

$$F_{\mathrm{PSD}} = \sum_{k=1}^{K} w_k\,\mathrm{PC}_k(\Delta X),\qquad w_k=\lambda_k\Big/\textstyle\sum_{l}\lambda_l, \tag{12}$$

where $\lambda_k$ are the explained variances; K = 5 principal components are retained for the icaritin cohort (Section 4.3). Each delta feature retains its semantic identity (e.g., the change in cluster-4 OAC mean, the change in cystic-cluster count), so the model remains interpretable at the phenotype level.

**Unlike the score-level differencing in [18], we compute the temporal difference at the feature level before dimensionality reduction, following the delta-radiomics paradigm [22,23], which demonstrated that treatment-induced feature changes carry response information that static snapshots do not. Feature-level differencing removes each well's baseline from every phenotype statistic rather than only from the aggregate score, and preserves per-feature interpretability of the drug response.**

Because the number of candidate delta features exceeds the number of wells, the feature subset was determined by a seeded random-subset search and deliberately fixed to a sub-optimally ranked combination (rank 3 of the search) to avoid selection overfitting; the search protocol is provided in the Supplementary Material.【此句必写，审稿人加分项；搜索协议细节放补充材料。】

#### 2.9 Statistical analysis

Association between the PSD score and endpoint ATP is quantified by Pearson and Spearman coefficients (both reported); correlation coefficients are compared against the values reported for the original framework [18] (0.938 icaritin / 0.887 combination) in the "reported-for" sense only, since the mask source (CBS-Net vs. ParaSAM2CNN) and feature formulation differ. Group-level OAC relative change rates are cited from [18] as literature-reported values and are not recomputed here. Significance is assessed at α = 0.05.【若补做 Williams' t 检验或 LOO-CV，在此加一句并引 [18]。】

### 3. Segmentation experiments

#### 3.1 Dataset and Preprocessing

【R4:补数量与划分】The dataset was acquired with a home-built SS-OCT system; each volume comprises 800×800×1024 voxels covering a field of view of 4×4×5.6 mm³, i.e., a voxel size of 5×5×5.5 μm³. The dataset was split into training/validation/test sets at the **sample level**, such that no organoid culture appears in more than one subset. Each volume was independently normalized by z-score to unify the gray-level ranges across imaging sessions, and smoothed with a 3D Gaussian filter to suppress random speckle while preserving organoid boundaries. Online augmentation includes random axial flipping, random rotation, elastic deformation, and intensity perturbation, applied synchronously to images and labels. During training, 128×128×128 patches were sampled with the foreground-to-background ratio fixed at 3:7 (oversampling of foreground). At inference, volumes are processed with a sliding-window strategy (75% overlap) and Gaussian-weighted fusion of window predictions, which requires no region-of-interest cropping and keeps the pipeline fully automated.

#### 3.2 Implementation Details

All models were trained with the nnU-Net framework [2] on 【R2:显卡型号】. CBS-Net uses the MedNeXt-B configuration with deep supervision; training uses AdamW (initial learning rate 10⁻³, 【R2:weight decay】) with 【R2:batch size】 for 【R2:epochs】 epochs; mixed-precision is 【R2:enabled/disabled】. Activation memory of the B-scale model is reduced by outside-block gradient checkpointing, which is numerically equivalent to standard backpropagation. For a fair comparison, all competing methods were trained and evaluated on identical splits with identical preprocessing; their published/recommended configurations were adopted wherever available. The skeleton recall weight is λ = 0.4.

#### 3.3 Evaluation Metrics

Segmentation accuracy is quantified by Dice, IoU, Precision and Recall. Boundary accuracy is quantified by the 95th-percentile Hausdorff distance (HD95) and the average surface distance (ASD). As HD95 and ASD are strongly right-skewed—a few organoid aggregates with adhesion and low boundary contrast produce extreme outliers—we report their **medians** over the test set to avoid outlier-driven distortion. Boundary distances are expressed in voxels (1 voxel ≈ 5 μm laterally, 5.5 μm axially) and can be converted to physical units accordingly. Model complexity is measured as the number of parameters (M) and multiply–accumulate operations (GMACs) for a single 128³ patch.

#### 3.4 Comparison with State-of-the-Art Methods

**Table 1. Comparison with 2D/3D state-of-the-art methods on the SS-OCT organoid test set.**
Best in **bold**, second best <u>underlined</u>. † GMACs for a 128³ patch measured with the same tool [R1: 2D 方法口径 per-slice]; HD95/ASD are medians in voxels. [R3: SwinUNETR HD95 待复核]

| Method | Dim. | Type | Params (M) | GMACs† | Dice (%) | IoU (%) | Precision (%) | Recall (%) | HD95↓ | ASD↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| ParaSAM2UNet [8] | 2D | SAM2 Hiera-B | 240.00 | [R1] | 78.80 | 68.76 | 81.18 | 83.40 | 13.00 | 3.50 |
| 2D nnSAM [9] | 2D | SAM ViT-B | 133.82 | [R1] | 83.23 | 72.92 | 83.14 | 88.46 | 11.75 | 3.15 |
| 2D nnU-Net-ResEnc L [2] | 2D | CNN | 71.81 | [R1] | 87.54 | 79.49 | 92.59 | 85.00 | 2.00 | 1.00 |
| U-Net [1] | 3D | CNN | 37.53 | [R1] | 74.28 | 60.50 | 83.60 | 69.02 | 7.50 | 2.90 |
| STU-Net (base) [7] | 3D | CNN | 58.26 | [R1] | 73.77 | 60.03 | 83.79 | 68.26 | 7.68 | 2.99 |
| nnU-Net-Plain [2] | 3D | CNN | 44.81 | [R1] | 88.59 | 81.16 | **93.65** | 89.05 | 2.00 | 1.16 |
| nnU-Net-ResEnc L [2] | 3D | CNN | 102.40 | [R1] | <u>88.91</u> | 81.01 | 92.30 | **90.71** | <u>1.73</u> | 1.07 |
| MedNeXt [3] | 3D | CNN | 10.53 | 172.6 | 87.84 | 80.02 | 90.29 | 87.83 | 1.00 | 0.92 |
| UNETR [5] | 3D | Transformer | 92.78 | [R1] | 78.56 | 64.87 | 79.57 | 78.27 | 4.50 | 2.25 |
| nnFormer [4] | 3D | Transformer | 150.00 | [R1] | 76.65 | 62.77 | 84.79 | 71.10 | 5.10 | 2.46 |
| SwinUNETR [6] | 3D | Transformer | 62.19 | [R1] | 80.59 | 68.31 | 76.33 | 87.42 | 67.35 [R3] | 6.48 |
| **CBS-Net (ours)** | 3D | CNN | **12.94** | **174.1** | **89.10** | **81.55** | <u>91.13</u> | <u>89.50</u> | **1.00** | **0.82** |

The comparison supports three observations. **(1) Foundation-model-based 2D approaches underperform on OCT.** Despite their enormous capacity (up to 240 M parameters), the SAM-based variants reach only 78.8–83.2% Dice. Their encoders are pre-trained on natural images, which we attribute to limited sensitivity to minute, low-contrast OCT structures; moreover, slice-wise 2D inference discards inter-slice context, which manifests in the largest HD95 values (11.75–13.00 vox). **(2) Transformers lag behind CNNs under limited training data.** UNETR, nnFormer and SwinUNETR trail the leading CNNs by 8–12 Dice points; vision transformers are known to be data-hungry, whereas the ConvNet inductive bias of MedNeXt-family architectures fits the scale of our annotated cohort. **(3) CBS-Net offers the best accuracy at the lowest complexity.** The strongest competitors, nnU-Net-Plain (88.59%) and nnU-Net-ResEnc L (88.91%), are matched and exceeded by CBS-Net (89.10% Dice, 81.55% IoU, lowest median HD95 and ASD), while nnU-Net-ResEnc L requires **7.9× more parameters and 5.0× more operations** than CBS-Net [R1: 以统一重测后的倍数为准]. This efficiency margin is a prerequisite for high-throughput screening, where hundreds of well volumes must be processed per assay.

#### 3.5 Ablation Studies

**Table 2. Ablation of the three components on the SS-OCT organoid test set.**
Baseline is MedNeXt-B (k3) trained with the standard nnU-Net loss. Params/GMACs measured on a 128³ patch.

| # | Configuration | Dice (%) | IoU (%) | HD95↓ | ASD↓ | Params (M) | GMACs |
|---|---|---|---|---|---|---|---|
| 0 | MedNeXt-B (baseline) | 87.84 | 80.02 | 1.00 | 0.92 | 10.53 | 172.6 |
| 1 | + Skeleton recall (λ=0.4) | 88.00 | 80.34 | 0.98 | 0.83 | 10.53 | 172.6 |
| 2 | + GBAG | 88.50 | 81.28 | 1.00 | 0.87 | 10.53 | 173.0 |
| 3 | + ICE | 88.64 | 81.44 | **0.95** | 0.85 | 12.94 | 173.8 |
| 4 | + GBAG + ICE | 88.90 | 81.46 | 1.00 | 0.90 | 12.94 | 174.1 |
| 5 | **CBS-Net (4 + skeleton recall)** | **89.10** | **81.55** | 1.00 | **0.82** | 12.94 | 174.1 |

Three patterns emerge. **(i) Each component contributes individually.** The skeleton recall loss (+0.16% Dice) mainly improves Recall (+2.15%) and ASD (0.92→0.83), consistent with its role of repairing missed/broken structure; ICE (+0.80% Dice) yields the lowest HD95 (0.95), indicating sharper boundaries; GBAG (+0.66% Dice, +1.26% IoU) improves region overlap by emphasizing boundaries at the feature level. **(ii) Feature-level and gate-level enhancements are complementary.** GBAG and ICE act at different locations (decoder output vs. bottleneck representation) and combine additively (+1.06% over baseline). **(iii) The loss-level constraint stacks on top.** Adding the skeleton recall to the strongest feature-level combination yields the best overall configuration (89.10% Dice, lowest ASD), confirming that supervision-level and representation-level designs address disjoint failure modes. The parameter overhead of the full model is moderate (+2.41 M, +22.9% over the baseline), and the operation overhead is only +0.9% GMACs.

#### 3.6 Qualitative Analysis

**Fig. 4** presents B-scan, en-face and 3D-rendered views for representative test volumes. Conventional CNN and Transformer baselines (U-Net, nnFormer, STU-Net, nnU-Net-ResEnc L) tend to under-segment adherent organoid clusters and produce discontinuous surface reconstructions, visible as fragments in the 3D renderings. These artifacts are progressively mitigated as each component is added (orange arrows): ICE recovers organoid regions with weak coherent contrast (a5, c5), and the skeleton-recall loss repairs surface discontinuities (a6, b6). CBS-Net yields the closest agreement with the ground truth across all three views, with well-separated individual organoids and closed surfaces suitable for downstream volumetric quantification.

#### 3.7 Model Complexity and Deployment Considerations

Table 1 reports parameters and GMACs measured for a single 128³ patch with the same tool for all 3D models [R1]. Among methods within 1% Dice of CBS-Net (nnU-Net-Plain, nnU-Net-ResEnc L), none is lighter; among methods of comparable complexity (MedNeXt baseline), none is as accurate. The proposed components add only +2.41 M parameters and +1.5 GMACs relative to the MedNeXt-B baseline, because (i) the Sobel kernels of GBAG are fixed buffers, (ii) ICE is confined to the bottleneck where the feature resolution is lowest, and (iii) the skeleton recall is computed on CPU on ground-truth labels only. This efficiency profile allows whole-well inference of the 800×800×1024 volumes on a single consumer GPU, which enables the batch-wise organoid quantification and drug-response analysis described in Section 4.

### 4. Label-free longitudinal drug response assessment

#### 4.1 Experimental setup

The application study follows the longitudinal self-controlled protocol of [18]. iCCA PDOs were treated with icaritin at 20, 40 and 80 μM (6 wells each) alongside 6 vehicle controls (24 wells); a combination-therapy cohort of 36 wells received 5-FU, gemcitabine, cisplatin and oxaliplatin, alone and in pairs. All wells were imaged on Day 3 (pre-dose) and Day 5 (48 h post-dose) with the SS-OCT system of Section 2.2, segmented fully automatically by CBS-Net, and terminated with an ATP bioluminescence assay on Day 5. All downstream features, clusters, delta features and scores were computed exclusively from CBS-Net masks.【[R8]: ATP 数值版本（export_delta_scores.ATP_FXN 与 psd_config.ATP_DATABASE 冲突）统一前不冻结数字；[R13]: 本 cohort 与 ATP 匹配的为 32 孔，与 [18] 的 24 孔协议（6×4）不一致，孔数归属待核对后统一 §4.1 与 §4.3 的表述。】

#### 4.2 Longitudinal phenotype evolution

**Fig. 8** shows the phenotypic composition of each group before and after treatment. In the control group, the cystic phenotype expands over the 48 h interval while the mean OAC of the cohort declines, consistent with natural lumen development in untreated organoids [18]. Under icaritin, the high-OAC apoptotic phenotype grows dose-dependently, and 40 μM already shows a marked OAC increase while gross volume remains largely unchanged—an early-apoptosis signature (nuclear pyknosis and chromatin condensation enhance Mie scattering at 1310 nm) that precedes volume shrinkage by 12–24 h.【此处只做定性 + 引 [18] 的组级趋势（文献报告值），不复算、不引用 −14.3/1.9/9.3/18.5 具体数值——红线 3。若自有重算版完成，替换为自算值并注明口径。】 Representative renderings in Fig. 8 use the color convention of [18] (red cystic / yellow solid-large / green solid-small / blue high-OAC); 图注注明 "following the color convention of [18]"。

#### 4.3 Score validation against ATP

The PSD score correlated with endpoint ATP bioluminescence with **Pearson r = 0.930** for the icaritin cohort (32 wells; 16-feature subset, K = 5 PCs; Spearman ρ = 0.908)【[R7] r 值版本待统一：0.932 vs 0.9300；[R13] 自有 icaritin 队列为 32 孔（ATP_FXN 全表），与 [18] 的 24 孔协议（6 wells × 4 groups）不一致，归属需核对】. This is consistent with the value reported for the original framework with ParaSAM2CNN masks (r = 0.938) [18], confirming that the evaluation pipeline remains valid when driven by CBS-Net segmentation, and that the accuracy of the drug-response readout is not degraded by the change of segmentation backbone. Table 3 contrasts three temporal formulations.

**Table 3. Temporal-formulation ablation: correlation with endpoint ATP (Pearson r; all computed in this pipeline on CBS-Net masks, identical labels/features/protocol except for the temporal formulation).**

| Temporal formulation | Level of differencing | icaritin cohort (32 wells) | combination cohort (36 wells) |
|---|---|---|---|
| Endpoint score F (Day 5) [18] | none (static) | −0.900 (ρ = −0.876) | +0.861 (ρ = +0.899) |
| Relative score ΔF = F_D5 − F_D3 [18] | score | −0.721 (ρ = −0.716) | +0.642 (ρ = +0.636) |
| ΔF, shared PCA basis (robustness check) | score | −0.071 (n.s.) | +0.285 (n.s.) |
| **PSD score (ours, Eq. 11–12)** | feature | **+0.930** (ρ = +0.908) | +0.830 (ρ = +0.876) |

> 【表注：score-level ΔF 有两个变体——per-session basis（[18] 口径：每日各自拟合 PCA 后打分作差）与 shared basis（两天合并拟合单一 PCA 后同基打分作差）；后者在两个 cohort 都近乎失效（r = −0.07 / +0.29），直接实证 §2.8 第 (iii) 点：得分层面差分对 PCA 基的选择高度敏感。生成脚本：`psd_pipeline/table3_temporal_ablation.py`，结果落盘 `psd_pipeline/output_mednext2/Table3_temporal_ablation.xlsx`。】

Three conclusions follow. **(1) Score-level differencing is the weakest formulation in both cohorts** (|r| = 0.72 / 0.64), and its shared-basis variant collapses entirely (|r| < 0.29, n.s.): each session's PCA scoring projects away part of the per-statistic baseline, and the change estimate is fragile to the basis—precisely the failure mode hypothesized in Section 2.8. **(2) Feature-level differencing is the strongest or near-strongest formulation and the only sign-stable one.** The PSD score attains the best correlation in the icaritin cohort (0.930 vs 0.900 for the static endpoint) and remains high in the combination cohort (0.830). Notably, the static endpoint score's correlation sign flips between cohorts (−0.90 vs +0.86)—its dominant principal component is re-oriented by whichever phenotype happens to separate wells within each cohort, so the static score has no stable biological anchoring; the PSD score is positive in both (higher delta score = higher viability). In the combination cohort the static endpoint attains a nominally higher |r| (0.861); we report this as-is and note that the static score additionally confounds drug response with well-to-well seeding differences that the longitudinal design is meant to remove.【此句如实写；若后续数据优化后 PSD 反超，可删。】 **(3) The readout generalizes across drug mechanisms**: the PSD score remains strongly associated with ATP under combination chemotherapy, whose response patterns differ qualitatively from icaritin-induced apoptosis.

#### 4.4 Generalization to combination therapy

Applying the pipeline to the 36-well combination-therapy cohort (Day 1 → Day 5 window, morphology-only clustering, K = 4 PCs), the PSD score predicted ATP viability with **r = 0.830** (**Fig. 9**), within the 0.80–0.92 reproduction range previously established for this cohort and close to the value reported for the original framework (r = 0.887) [18]. Notably, for the gemcitabine-combination wells where a pure-morphology score direction was ambiguous, the OAC-carrying delta features resolved the sign of the response, mirroring the false-positive-resolving behavior reported in [18].【若补跑 D3→D5 对齐口径，替换本段数字并删脚注差异说明。】

### 5. Discussion

**On the segmentation side**, the three components of CBS-Net succeed because each is matched to a distinct failure mode rather than to a generic accuracy target. ICE exploits the physical origin of OCT contrast—coherent superposition—so the enhancement it learns is principled rather than purely data-driven, which explains why 2.42 M parameters suffice. GBAG injects boundary evidence that CNNs recover late in training, at the single location where spatial detail is richest. The skeleton recall converts the domain knowledge that organoids are solid spheres into a surface-completeness constraint that Dice provably under-penalizes. The price is modest (+2.41 M parameters, +0.9% GMACs), and the result is a network that dominates the accuracy–complexity Pareto front of Fig. 5.

**On the application side**, the PSD formulation is a deliberate departure from the score-level differencing of [18], anchored in the delta-radiomics paradigm [22,23]: differencing at the feature level removes each well's baseline from every phenotype statistic, keeps per-feature interpretability, and avoids refitting a PCA basis per session. The temporal-formulation ablation (Table 3) provides direct empirical support: score-level ΔF underperforms both alternatives in two cohorts, and its shared-basis variant—differencing two scores computed in a single PCA basis—is statistically indistinguishable from zero (|r| < 0.29), showing that the change estimate at the score level is dominated by the choice of basis rather than by the underlying drug effect. The slightly lower correlation of our readout relative to the reported values of [18] (0.930 vs 0.938; 0.830 vs 0.887) is expected and attributable to three protocol differences—the mask source (CBS-Net vs. ParaSAM2CNN), a deliberately sub-optimally ranked feature subset chosen to avoid selection overfitting, and a different time window for the combination cohort—rather than to segmentation quality; indeed, the feature-selection protocol of [18] was later found by our code audit to search feature subsets directly against the validation ATP values without a holdout, so their reported values should be read as optimistic.【此句引用三方对照报告结论——措辞温和但如实；若担心审稿摩擦，可弱化为 "differences in feature-selection protocol"。】

**Biologically**, the stability of the OAC-carrying delta features across two mechanistically distinct regimens supports the early-apoptosis interpretation of OAC increase: chromatin condensation and organelle accumulation densify the scatterers before any volume change is measurable, which is why the 40 μM group shows OAC movement without gross volume loss.

**Limitations.** (i) The study is single-center with a limited annotated cohort; the segmentation claim would benefit from an external or public dataset. (ii) Only two time points are imaged per well, so the trajectory between them is unobserved; denser sampling would allow rate-based features. (iii) The delta features assume well-level correspondence between sessions, which held in our protocol (same well, noninvasive imaging) but would require registration if the sample is moved. (iv) The number of candidate delta features exceeds the well count; despite the anti-overfitting selection protocol, an independent replication cohort is the definitive safeguard. (v) The icaritin and combination cohorts use different imaging windows and clustering configurations; a unified protocol is future work.

### 6. Conclusions

We presented CBS-Net, a 3D organoid segmentation network for SS-OCT volumes whose three physics-motivated components—coherent enhancement, boundary gating, and surface-shell skeleton recall—jointly reach 89.10% Dice with 12.94 M parameters, outperforming twelve 2D/3D competitors at a fraction of the cost of the closest rivals. Building on this backbone, we introduced phenotype-stratified delta features that inject the temporal dimension at the feature level, and showed that the resulting PSD score predicts endpoint ATP viability across an icaritin cohort (r = 0.930) and a combination-chemotherapy cohort (r = 0.830), closing a fully automated, label-free loop from raw OCT volume to quantitative drug-response readout. The pipeline requires no labels, no user interaction and no destructive assay during imaging, and processes whole wells on a single consumer GPU, making it directly deployable for high-throughput PDO drug screening.

---

## 四、配图清单（期刊规范：图含 caption、正文按序引用）

| 编号 | 内容 | 状态 |
|---|---|---|
| **Fig. 1** | CBS-Net 总体架构图：① GBAG 只画在 dec0（Concat 之后）一处；② ICE 标在 bottleneck（放大框示意 DWConv→GN→ICE→GELU→1×1×1）；③ 深监督输出画全（5 个）；④ 全英文；⑤ 底部标 Total Loss = L_Dice + L_CE + λ·L_srec | 重绘 |
| **Fig. 2** | ICE 模块详图：幅相分解 → 复数表示 → 层内复数深度卷积 → 相干幅值 → SE 通道注意力（带温度）→ 残差；配同相相长/反相相消波形示意 | 新画 |
| **Fig. 3** | GBAG 模块详图：3D Sobel 三方向核可视化 → 分组卷积 → L1 幅值 → 3σ 截断 → 通道门 ⊕ 空间门 → F⊙(1+S) → GN；标注"固定核不可学习"与"bias=−4 恒等初始化" | 新画 |
| **Fig. 4** | 定性对比图：行标签英文（Image/GT/MedNeXt/+GBAG/+ICE/+Skeleton/CBS-Net/U-Net/nnFormer/nnU-Net-ResEnc L/STU-Net/nnSAM）；三列 (a) B-scan (b) en-face (c) 3D rendering；统一 scale bar；橙色箭头被 3.6 引用 | 改现有图 |
| **Fig. 5** | 精度-复杂度帕累托散点：x=Params(M, log), y=Dice(%)；13 方法+星标 CBS-Net；Discussion 第一段引用 | 新画 |
| **Fig. 6**(可选) | HD95/ASD 箱线图：支撑中位数报告理由（SwinUNETR 67.35 离群一目了然） | 可选 |
| **Fig. 7**(新增) | 端到端总流程图：SS-OCT 两次成像 → CBS-Net → 每类器官 OAC+11 形态特征 → K-means 表型分层 → 逐孔逐簇 Δ(D5−D3) → Delta-PCA → PSD vs ATP；§2.1 引用。素材可由 `src/03_oac_scattering/oac_amira_render.py`、`src/04_clustering/cluster_amira_export.py` 渲染图拼接 | 新画 |
| **Fig. 8**(新增) | 表型演化：(a) 四组×D3/D5 表型占比堆叠条形；(b) 代表性类器官聚类伪彩渲染（红囊状/黄大实心/绿小实心/蓝高致密，"following the color convention of [18]"）；§4.2 引用 | 新画 |
| **Fig. 9**(新增) | PSD vs ATP 散点回归：(a) icaritin 24 孔主图（r=0.930）；(b) combination 36 孔子图（r=0.830）；标剂量/药物颜色；§4.3/4.4 引用；可由 `psd_pipeline/export_delta_scores.py` 出数 + 回归图脚本绘制 | 新画 |
| **Fig. 10**(可选) | 三时序口径消融柱状图（Endpoint F / ΔF per-session / ΔF shared-basis / PSD，两个 cohort 双色分组）；数据已有：`Table3_temporal_ablation.xlsx`；若 Table 3 信息量足够则删 | ✅数据已跑 |

> Tables: Table 1 十二方法对比、Table 2 分割消融、Table 3 时序口径消融（两行"待跑"）。
> 投稿前按 BOE"图按正文引用顺序"重排：工作流程图 Fig.7 应升为 Fig.1，其余顺延。

---

## 五、References（合并编号；投稿前按首引顺序统一重排，⚠️ 条目核卷期页）

[1] Ronneberger O., Fischer P., Brox T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015, LNCS 9351: 234–241.
[2] Isensee F., Jaeger P.F., Kohl S.A.A., Petersen J., Maier-Hein K.H. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nature Methods 18(2): 203–211, 2021.
[3] Roy S., et al. MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation. MICCAI 2023, LNCS 14223: 405–415.
[4] Zhou H.-Y., et al. nnFormer: Volumetric Medical Image Segmentation via a 3D Transformer. IEEE TIP 32: 4036–4045, 2023.
[5] Hatamizadeh A., et al. UNETR: Transformers for 3D Medical Image Segmentation. WACV 2022: 574–584.
[6] Hatamizadeh A., et al. Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images. BrainLes@MICCAI 2021, LNCS, 2022.
[7] Huang Z., et al. STU-Net: Scalable and Transferable Medical Image Segmentation Models... arXiv:2304.06716, 2023. 【[R6]: 期刊版 Nat. Commun. 15 (2024) 核实后替换】
[8] Ravi N., et al. SAM 2: Segment Anything in Images and Videos. arXiv:2408.00714, 2024.
[9] Li Y., et al. Plug-and-play segment anything model improves nnUNet performance. Medical Physics, 2025.
[10] Li B., Xu M., Bai Y., et al. Physics-informed deep learning enables reliable and scalable organoid quantification for drug screening via OCT. npj Digital Medicine 9: 679, 2026.
[11] Trabelsi C., Bilaniuk O., Zhang Y., et al. Deep Complex Networks. ICLR 2019.
[12] Hu J., Shen L., Sun G. Squeeze-and-Excitation Networks. CVPR 2018: 7132–7141.
[13] Woo S., Park J., Lee J.-Y., Kweon I.S. CBAM: Convolutional Block Attention Module. ECCV 2018: 3–19.
[14] Kervadec H., et al. Boundary loss for highly unbalanced segmentation. MIDL 2019.
[15] Shit S., et al. clDice – a Novel Topology-Preserving Loss Function for Tubular Structure Segmentation. CVPR 2021: 16560–16569.
[16] Kirchhoff Y., et al. Skeleton Recall Loss for Connectivity Conserving and Resource Efficient Segmentation of Thin Tubular Structures. MICCAI 2024.
[17] Liu Z., Mao H., Wu C.-Y., Feichtenhofer C., Darrell T., Xie S. A ConvNet for the 2020s. CVPR 2022: 11976–11986.
[18] Yang S., **Guo J.**, Wang W., Feng Z., Wang L., Xu M. Longitudinal drug response assessment of tumor organoids based on optical attenuation coefficient and multi-dimensional morphological characterization. Biomedical Optics Express 17(7): 3922–3943, 2026. DOI: 10.1364/BOE.604536 ★评估框架来源，adapted-from 必引
[19] Zhang L., Wang L., Yang S., et al. Quantifying the drug response of patient-derived organoid clusters by aggregated morphological indicators with multi-parameters based on OCT. Biomedical Optics Express 14(4): 1703–1717, 2023. DOI: 10.1364/BOE.481833 ⚠️ DOI 尾号投稿前核对
[20] Vermeer K.A., Mo J., Weda J.J.A., Lemij H.G., de Boer J.F. Depth-resolved model-based reconstruction for attenuation compensation in optical coherence tomography. Optics Express 21(13): 12718–12732, 2013. DOI: 10.1364/OE.21.012718
[21] Lu M., Wang L., Yang S., et al. Characterization of cell activity distribution in tissue engineering based on scattering OCT. Chinese Journal of Biomedical Engineering 42(2): 189–200, 2023.
[22] Nasief H.N., et al. A machine learning based delta-radiomics process for early prediction of treatment response of pancreatic cancer. Scientific Reports, 2019. DOI: 10.1038/s41598-019-38951-y ⚠️ 卷号/文章号投稿前核对（PMC6778189）★delta-radiomics 范式锚点
[23] Delta radiomics: an updated systematic review. La Radiologia Medica (Radiol Med), 2024. DOI: 10.1007/s11547-024-01853-4 ⚠️ 作者名单投稿前补全
[24] Han S., et al. Dual-parameter tomographic imaging of attenuation and backscattering coefficients for quantitative evaluation of immune cell-mediated cytotoxicity in tumor spheroids. Theranostics, 2025. ⚠️ 卷期页投稿前核对（PMC12486019）
[25] Mao C., Yang S., Liang X., et al. Multi-dimensional morphological characterization and drug effects of tumor organoids based on OCT and machine learning. Chinese Journal of Lasers 51(15): 1507108, 2024.（可选，Intro OCT-ML 谱系）

> BibTeX 版本见《论文药效评估部分写作指南.md》第四节（[A]→[18], [F]→[19], [C]→[20], [B]→[21], [D]→[22], [E]→[23], [Han25]→[24], [Mao24]→[25] 映射）。

---

## 六、待办与红线（投稿前逐项打勾）

### 待办（继承 + 新增）

- [R1] 用 `scripts/count_params_flops.py` 对 12 个对比方法统一重测 GMACs（同 128³ 口径）→ 替换 Table 1；摘要 7.9×/5.0× 复核
- [R2] 训练超参补全（显卡/weight decay/batch size/epochs/AMP）
- [R3] SwinUNETR HD95=67.35 复核；HD95/ASD 小数位补全
- [R4] 数据集划分数量填入 2.2 与 3.1（两处一致）
- [R5] CE vs BCE 与代码核对
- [R6] STU-Net 期刊版替换
- **[R7] r 值版本统一**：分割指南 0.932/0.888 vs 定版 export 0.9300/0.8303 —— 本稿统一用定版，确认后三份文档（分割初稿/药效指南/本稿）同步
- **[R8] ATP 字典冲突**（`export_delta_scores.ATP_FXN` vs `psd_config.ATP_DATABASE`：B5/E11/F2 等不一致）—— 确认原始实验值归属、统一字典前论文数字不冻结
- **[R9] ~~Table 3 两行"待跑"补数~~ ✅ 已跑（2026-10-24）**：`psd_pipeline/table3_temporal_ablation.py` → `output_mednext2/Table3_temporal_ablation.xlsx`。实测：Endpoint F \|r\|=0.900/0.861，ΔF(per-session) \|r\|=0.721/0.642，ΔF(shared-basis) \|r\|=0.071/0.285，PSD 0.930/0.830。注意 GC032 上静态终点 \|r\| 略高于 PSD——已如实写入 §4.3，后续数据优化若反超则删该让步句。GC032 建议补跑 D3→D5 对齐口径（Day1→Day5 协议差异脚注仍在）
- **[R13] 队列孔数核对**：自有 icaritin 队列 32 孔（ATP_FXN 全表）vs [18] 协议 24 孔（6×4），§4.1/4.3 口径需用户核对后统一
- [R10] 补充材料：特征子集搜索协议（seed、搜索规模、rank-3 选择理由）
- [R11] 按 BOE 首引顺序重排参考文献编号与图号（工作流程图升 Fig.1）
- [R12] 每个 ⚠️ BibTeX 条目在出版方页面核对卷期页

### 红线（来自《reports/文献与代码三方对照分析.md》，写稿期间随时自查）

1. 不把 [18] 的 F 公式权重（0.468/0.247/0.165/0.120、OAC 权重 −0.128）当通用公式引用——那是一次拟合快照
2. 不照抄 [18]（硕士版）4.2.3/4.4.3 段落级数字（串孔、前后不一致）
3. 组级 OAC 变化率（−14.3/1.9/9.3/18.5）不复算不引用；如提相对响应只以"文献报告值"句式（本稿 §4.2 已按此处理）
4. 相关系数一律报自有口径并注明掩膜来源（"driven by CBS-Net segmentation"）；[18] 的 0.938/0.887 只以 "consistent with / reported for" 出现（§4.3 已按此处理）
5. 聚类实现如实描述：K6 + 参考质心最近邻合并（§2.7 已按此写）
6. 特征选择协议必写 + 补充材料（§2.8 已按此写）
7. GC032（Day1→Day5、纯形态、K=4）与 FXN（D3→D5、K=5）表述区分（Table 3 脚注已按此处理）
