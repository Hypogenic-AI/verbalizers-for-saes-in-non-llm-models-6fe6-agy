# Downloaded Papers

This directory contains 14 peer-reviewed and preprint papers covering Sparse Autoencoder (SAE) verbalizers, activation oracles, non-LLM SAEs (time series, proteins, genomics, vision), and automated interpretability evaluation methodologies.

1. **[SAEVerbalizer: Generating Explanations for Sparse Autoencoder Features via Representation Verbalization](2608.13538_SAEVerbalizer.pdf)**
   - **Authors**: Weihan Meng, Hongzhu Guo, Yi Jing, Dewen Liu, Zijun Yao, Xiaozhi Wang, Lei Hou, Juanzi Li
   - **Year**: 2026
   - **arXiv**: `2608.13538`
   - **Why relevant**: Introduces the core decoder-direction verbalizer architecture (norm-matched additive injection at layer $L_{\text{inj}}$, partial downstream fine-tuning, and affine representation-space adapters for cross-model transfer) plus compositional joint-injection and sign-reversal evaluations.

2. **[Interpreting Diffusion Model Activations in Natural Language (DAO)](2611.28621_DAO_Diffusion_Activation_Oracle.pdf)**
   - **Authors**: Yukinori Yamamoto, Kotaro Yoshida, Ryotaro Shimizu
   - **Year**: 2026
   - **arXiv**: `2611.28621`
   - **Why relevant**: Extends Activation Oracles / LatentQA to a non-LLM modality (diffusion models) via a trainable cross-modal projector mapping non-LLM activations into an LLM decoder, enabling open-ended QA, steering, and attribution patching.

3. **[Activation Oracles: Training and Evaluating LLMs as General-Purpose Activation Explainers](2512.15674_Activation_Oracles.pdf)**
   - **Authors**: Adam Karvonen, James Chua, Clément Dumas, Kit Fraser-Taliente, Subhash Kantamneni, Julian Minder, Euan Ong, Arnab Sen Sharma, Daniel Wen, Owain Evans, Samuel Marks
   - **Year**: 2025 / 2026
   - **arXiv**: `2512.15674`
   - **Why relevant**: Establishes norm-matched steering injection on placeholder tokens (`?`) and diversified multi-task verbalizer training (system-prompt QA, classification, context prediction) that generalizes strongly out-of-distribution, including to SAE feature vectors.

4. **[LatentQA: Teaching LLMs to Decode Activations into Natural Language](2412.08686_LatentQA.pdf)**
   - **Authors**: Alexander Pan, Lijie Chen, Jacob Steinhardt
   - **Year**: 2024 / ICLR 2026
   - **arXiv**: `2412.08686`
   - **Why relevant**: Foundational Latent Interpretation Tuning (LIT) paradigm for training decoder LLMs to read and causally steer model activations via natural language QA.

5. **[Faithful Activation Verbalization: Reducing Hallucinations in LLM Representation Interpretation (AVPO)](2609.34033_Faithful_Activation_Verbalization.pdf)**
   - **Authors**: Haiyan Zhao, Zirui He, Wei Shi, Huiqi Deng, Na Zou, Mengnan Du
   - **Year**: 2026
   - **arXiv**: `2609.34033`
   - **Why relevant**: Proposes a Q-Former cross-attention adapter + two-stage verbalization with DPO rewards for gist/detail recoverability and hallucination reduction; directly relevant to adapter design and faithfulness auditing.

6. **[Dissecting Chronos: Sparse Autoencoders Reveal Causal Feature Hierarchies in Time Series Foundation Models](2603.10071_Dissecting_Chronos_TimeSeries_SAEs.pdf)**
   - **Authors**: Anurag Mishra
   - **Year**: 2026 (ICLR 2026 Workshop on TSALM)
   - **arXiv**: `2603.10071`
   - **Why relevant**: First SAE study on a time-series foundation model (Chronos-T5-Large). Demonstrates 100% causally relevant TopK SAE features ($\Delta\text{CRPS} > 0$), a synthetic diagnostic concept taxonomy (11 temporal concepts), and ETT ablation experiments, while highlighting that 82.8% of features remain unlabeled by heuristic correlation alone.

7. **[TSAE: Structured Sparse Autoencoders for Interpreting Time-Series Forecasting Models](2610.04925_TSAE_TimeSeries_SAEs.pdf)**
   - **Authors**: Baoxi Liu, Yi Xie
   - **Year**: 2026
   - **arXiv**: `2610.04925`
   - **Why relevant**: Introduces structured time-series SAEs (shared/private routing, gated encoding, conditional temporal continuity) on PatchTST + ETT datasets and the 6-axis TSEVAL diagnostic protocol (reconstruction, purity, physical calibration, forecast sensitivity, intervention, input baselines).

8. **[TimeSAE: Causal Sparse Decoding for Faithful Explanations of Black-Box Time Series Models](2601.09776_TimeSAE.pdf)**
   - **Authors**: Khalid Oublal, Quentin Bouniot, Qi Gan, Stephan Clémençon, Zeynep Akata
   - **Year**: 2026 (ICML 2026)
   - **arXiv**: `2601.09776`
   - **Why relevant**: Uses JumpReLU SAEs with causal counterfactual and compositional consistency objectives for explaining time-series models on synthetic and real datasets, providing faithfulness and causal evaluation frameworks.

9. **[InterPLM: Discovering Interpretable Features in Protein Language Models via Sparse Autoencoders](2412.12101_InterPLM_Protein_SAEs.pdf)**
   - **Authors**: Elana Simon, James Zou
   - **Year**: 2024 / 2025
   - **arXiv**: `2412.12101`
   - **Why relevant**: Trains and publicly releases SAEs for ESM-2 (8M and 650M) protein language models (a biological sequence domain without native natural language), evaluates features via domain-level F1 against 143 Swiss-Prot concepts, and demonstrates Claude-3.5-Sonnet LLM auto-interpretation and steering.

10. **[Sparse Autoencoders Reveal Interpretable Structure in Small Gene Language Models](2507.07486_Small_Gene_LM_SAEs.pdf)**
    - **Authors**: Haoxiang Guan, Jiyan He, Jie Zhang
    - **Year**: 2025 (AI4X 2025)
    - **arXiv**: `2507.07486`
    - **Why relevant**: Applies SAEs (32x expansion, 8,192 features) to HyenaDNA-small-32k on human genomic DNA, uncovering nucleotide-specific and JASPAR transcription factor binding site (TFBS) features with precision/recall/F1 metrics.

11. **[Language Models Can Explain Visual Features via Steering](2603.22593_Explain_Visual_Features_Steering.pdf)**
    - **Authors**: Javier Ferrando, Enrique Lopez-Cuena, Pablo Agustin Martin-Torres, Daniel Hinjos, Anna Arias-Duart, Dario Garcia-Gasulla
    - **Year**: 2026
    - **arXiv**: `2603.22593`
    - **Why relevant**: Introduces causal Steering-based and hybrid Steering-informed Top-k explanation of non-LLM (vision encoder) SAE features, demonstrating that combining causal interventions with top-activating examples achieves superior explanation quality.

12. **[Automatically Interpreting Millions of Features in Large Language Models](2410.13928_AutoInterp_Millions_Features.pdf)**
    - **Authors**: Gonçalo Paulo, Alex Mallen, Caden Juang, Nora Belrose
    - **Year**: 2024 / ICML 2025
    - **arXiv**: `2410.13928`
    - **Why relevant**: Standard open-source SAE auto-interpretability benchmark (`delphi`), introducing detection, fuzzing, surprisal, embedding, and intervention scoring metrics for evaluating natural-language feature explanations.

13. **[Descriptive Collision in Sparse Autoencoder Auto-Interpretability: When One Explanation Describes Many Features](2605.12874_Descriptive_Collision.pdf)**
    - **Authors**: Jordan F. McCann
    - **Year**: 2026
    - **arXiv**: `2605.12874`
    - **Why relevant**: Proves standard detection scoring is invariant to "descriptive collision" (many distinct features receiving identical generic explanations) and introduces **discrimination scoring** and **collision-adjusted detection**—essential for rigorously evaluating non-LLM SAE verbalizers.

14. **[Scoring Explanations Without Reading Them: Structural Shortcuts in Automated-Interpretability Evaluation Data](2610.37676_Structural_Shortcuts_AutoInterp.pdf)**
    - **Authors**: Xupeng Chen
    - **Year**: 2026
    - **arXiv**: `2610.37676`
    - **Why relevant**: Exposes structural shortcuts in Neuronpedia/delphi fuzzing and simulation evaluation items (where explanation-free rules achieve 0.969 balanced accuracy), establishing mandatory evaluation controls: random-offset natural windows, shuffled-explanation controls, and explanation-free baselines.
