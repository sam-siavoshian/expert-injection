# Related work for "expert injection": verified bibliography

Compiled 2026-12-23 (UTC). Web research only.

**The idea being positioned.** A frozen task expert of arbitrary architecture (CNN game policy, image classifier) is spliced into a frozen transformer LLM as if it were a hidden layer. Only a small bridge is trained: READ (cross-attention from the LLM residual stream at layer L to the expert's hidden activations), WRITE (projection from the LLM residual stream into the expert's hidden activations, so "go easy on me" changes the frozen expert's play), GATE (a router computed from the LLM residual stream that decides when the expert is used and leaves the LLM bit-identical when closed). Baseline: tool calling, where the LLM sees only the expert's output.

## How entries were verified

- Every arXiv entry: I opened `https://arxiv.org/abs/<id>` and read title, authors and date from the page's own `citation_*` metadata, plus the Comments / Journal-ref field. Author lists below are copied from those pages (first 3 + "et al." when a paper has more than 8 authors).
- Venue: taken from the arXiv Comments / Journal-ref field when the page states one. Where the page states none, the venue name comes from the Semantic Scholar API record for that arXiv ID, marked **(S2)**. In **(S2)** cases the conference *year* is my own knowledge, not something a page showed me. "arXiv" means I found no venue on either source.
- Two non-arXiv journal papers (Cicero, Jacobs et al. 1991) were verified on their Crossref DOI records, because science.org returned HTTP 403.
- For the closest 2026 papers I also read the arXiv HTML full text for architecture details; this is noted per entry. Statements about what a well-known older paper does (e.g. Flamingo's tanh gates) beyond its abstract are from my own knowledge of the paper.
- Anything I could not confirm is in the UNVERIFIED list near the end, not in the main lists or the BibTeX.

---

## 0. Closest prior work at a glance

| Paper | Expert is non-LLM | Expert frozen | LLM frozen | READ of expert activations | WRITE into expert | Learned GATE | Compared to tool calling |
|---|---|---|---|---|---|---|---|
| Bicameral Model (2605.11167) | no (second LM) | yes | yes | yes (MLP translation, not cross-attn) | yes | yes (sigmoid) | yes |
| Queen (2610.03695) | yes (Lc0) | yes | frozen in stage 1, tuned later | yes (gated cross-attn) | no | no (static tanh scalars) | no |
| LLAMIA (2609.00474) | yes (Lc0) | yes | frozen in stage 1, tuned in stage 2 | yes (projected state tokens) | no | no (tool call is an RL action) | yes |
| AI Mindmeld / LIP (2610.30215) | yes (protein, molecule models) | yes | yes | yes (affine writes into mid-layer slot tokens) | no | no | argued, as a complement |
| UniMaia (2605.27767) | yes (Lc0) | yes | n/a (text encoder + LoRA) | no | yes (zero-init ControlNet-style residuals) | no | no |
| GILL (2305.17216) | yes (image encoder, diffusion model) | yes | yes | yes (input embeddings) | yes (into generator's conditioning input) | yes (decision module on LLM hidden states) | no |
| OccamLLM (2406.06576) | yes (symbolic OccamNet, not pretrained) | n/a | yes | no | yes (decoder sets OccamNet weights) | yes (switch) | yes (code interpreter) |
| Skydive Duo (2612.27098) | partly (speech tower trained; frozen video DiT and frozen VLA policy in one experiment) | mixed | yes | yes | yes | modality switch, exact no-op when off | text relays |

---

## a) Composing frozen models with trained cross-attention or projections

1. **LLM Augmented LLMs: Expanding Capabilities through Composition (CALM).** Rachit Bansal, Bidisha Samanta, Siddharth Dalmia, et al. ICLR 2024 (S2). arXiv:2401.02412. https://arxiv.org/abs/2401.02412
   Cross-attention between the intermediate layers of a frozen anchor LLM and a frozen augmenting LLM; only the composition parameters are trained. Differs: the augmenting model is another language model, the flow is one way into the anchor, and there is no input-dependent gate.

2. **Flamingo: a Visual Language Model for Few-Shot Learning.** Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, et al. NeurIPS 2022. arXiv:2204.14198. https://arxiv.org/abs/2204.14198
   Interleaves tanh-gated cross-attention layers (gate initialised at zero) into a frozen LM to read a frozen vision encoder through a Perceiver Resampler. Differs: the gate is a static learned scalar per layer, not a per-input router; nothing is written back into the vision model.

3. **Multimodal Few-Shot Learning with Frozen Language Models (Frozen).** Maria Tsimpoukelli, Jacob Menick, Serkan Cabi, S. M. Ali Eslami, Oriol Vinyals, Felix Hill. NeurIPS 2021 (S2). arXiv:2106.13884. https://arxiv.org/abs/2106.13884
   Trains a vision encoder to emit prefix embeddings for a frozen LM. Differs: the "expert" side is trained, not frozen; input-level only.

4. **BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models.** Junnan Li, Dongxu Li, Silvio Savarese, Steven Hoi. ICML 2023 (S2). arXiv:2301.12597. https://arxiv.org/abs/2301.12597
   A trained Q-Former queries a frozen image encoder and feeds a frozen LLM as soft prompts. Differs: read-only, input-level, no gate, no write.

5. **Visual Instruction Tuning (LLaVA).** Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee. NeurIPS 2023 (Oral). arXiv:2304.08485. https://arxiv.org/abs/2304.08485
   A projection maps frozen CLIP features into LLM token space; the LLM is then fine-tuned. Differs: LLM not frozen; read-only.

6. **MAGMA -- Multimodal Augmentation of Generative Models through Adapter-based Finetuning.** Constantin Eichenberg, Sidney Black, Samuel Weinbach, Letitia Parcalabescu, Anette Frank. EMNLP 2022 (per arXiv comment). arXiv:2112.05253. https://arxiv.org/abs/2112.05253
   Frozen LM plus trained adapters and a visual prefix. Differs: read-only; the visual encoder is tuned.

7. **LLaMA-Adapter: Efficient Fine-tuning of Language Models with Zero-init Attention.** Renrui Zhang, Jiaming Han, Chris Liu, et al. ICLR 2024. arXiv:2303.16199. https://arxiv.org/abs/2303.16199
   Learnable prompts injected into upper layers through attention with a zero-initialised gating factor, so training starts from the unmodified model. Differs: the gate is a static scalar that opens during training; no external expert network.

8. **ClipCap: CLIP Prefix for Image Captioning.** Ron Mokady, Amir Hertz, Amit H. Bermano. arXiv 2021. arXiv:2111.09734. https://arxiv.org/abs/2111.09734
   A mapping network turns a frozen CLIP embedding into a prefix for a (optionally frozen) GPT-2. Differs: read-only prefix.

9. **Linearly Mapping from Image to Text Space (LiMBeR).** Jack Merullo, Louis Castricato, Carsten Eickhoff, Ellie Pavlick. ICLR 2023. arXiv:2209.15162. https://arxiv.org/abs/2209.15162
   A single linear map from frozen image encoders into a frozen LM suffices for captioning and VQA. Supports the premise that a tiny bridge between frozen models can work; read-only.

10. **MiniGPT-4: Enhancing Vision-Language Understanding with Advanced Large Language Models.** Deyao Zhu, Jun Chen, Xiaoqian Shen, Xiang Li, Mohamed Elhoseiny. ICLR 2024 (S2). arXiv:2304.10592. https://arxiv.org/abs/2304.10592
    One projection layer aligns a frozen visual encoder with a frozen LLM. Read-only.

11. **eP-ALM: Efficient Perceptual Augmentation of Language Models.** Mustafa Shukor, Corentin Dancette, Matthieu Cord. ICCV 2023. arXiv:2303.11403. https://arxiv.org/abs/2303.11403
    Freezes over 99% of parameters; trains one linear projection and one soft token to connect unimodal encoders to an LM. Read-only.

12. **Pretrained Transformers as Universal Computation Engines.** Kevin Lu, Aditya Grover, Pieter Abbeel, Igor Mordatch. arXiv 2021. arXiv:2103.05247. https://arxiv.org/abs/2103.05247
    A frozen language transformer with trained input/output layers handles non-language modalities. Background for treating frozen transformer blocks as generic computation.

13. **Frozen Transformers in Language Models Are Effective Visual Encoder Layers.** Ziqi Pang, Ziyang Xie, Yunze Man, Yu-Xiong Wang. ICLR 2024 (Spotlight). arXiv:2310.12973. https://arxiv.org/abs/2310.12973
    The mirror image of the proposed idea: a frozen LLM block is spliced into a vision encoder as a layer, with trained linear layers around it. Differs: direction is reversed, the surrounding vision model is trained, and there is no gate.

14. **Generating Images with Multimodal Language Models (GILL).** Jing Yu Koh, Daniel Fried, Ruslan Salakhutdinov. NeurIPS 2023. arXiv:2305.17216. https://arxiv.org/abs/2305.17216
    Frozen LLM fused with a frozen image encoder (read) and a frozen text-to-image model (write, via a mapping network from LLM hidden states), plus a learned decision module on LLM hidden states that chooses retrieve vs generate. This is a read + write + decision triple with frozen models. Differs: operates at input/output embedding spaces, the read and write experts are different networks, the write targets a generator's conditioning input instead of hidden activations of a policy, and the decision module chooses between two outputs instead of protecting the LLM.

15. **Grounding Language Models to Images for Multimodal Inputs and Outputs (FROMAGe).** Jing Yu Koh, Ruslan Salakhutdinov, Daniel Fried. ICML 2023. arXiv:2301.13823. https://arxiv.org/abs/2301.13823
    Frozen LM with trained input and output linear layers for image input and image retrieval. Input/output level only.

16. **NExT-GPT: Any-to-Any Multimodal LLM.** Shengqiong Wu, Hao Fei, Leigang Qu, Wei Ji, Tat-Seng Chua. ICML 2024 (Oral). arXiv:2309.05519. https://arxiv.org/abs/2309.05519
    Connects an LLM to frozen encoders and frozen diffusion decoders by training about 1% of parameters in projection layers. Differs: LLM receives LoRA-style tuning; write goes to decoder conditioning inputs.

17. **LISA: Reasoning Segmentation via Large Language Model.** Xin Lai, Zhuotao Tian, Yukang Chen, Yanwei Li, Yuhui Yuan, Shu Liu, Jiaya Jia. arXiv 2023. arXiv:2308.00692. https://arxiv.org/abs/2308.00692
    The hidden state of a special `<SEG>` token is decoded into a segmentation mask ("embedding-as-mask"). An example of LLM hidden states driving a vision expert; the LLM and mask decoder are trained.

18. **X-Fusion: Introducing New Modality to Frozen Large Language Models.** Sicheng Mo, Thao Nguyen, Xun Huang, et al. ICCV 2025 (S2). arXiv:2504.20996. https://arxiv.org/abs/2504.20996
    Keeps the LLM frozen and adds a trainable vision tower beside it. Differs: the added tower is trained from the task, not a pre-existing frozen expert.

19. **MolCA: Molecular Graph-Language Modeling with Cross-Modal Projector and Uni-Modal Adapter.** Zhiyuan Liu, Sihang Li, Yanchen Luo, Hao Fei, Yixin Cao, Kenji Kawaguchi, Xiang Wang, Tat-Seng Chua. EMNLP 2023 (main conference per arXiv comment). arXiv:2310.12798. https://arxiv.org/abs/2310.12798
    Q-Former bridge from a graph encoder to an LM, with LoRA on the LM. Shows the BLIP-2 recipe on a non-vision expert; read-only.

20. **PQA: Zero-shot Protein Question Answering for Free-form Scientific Enquiry with Large Language Models (Pika).** Eli M Carrami, Sahand Sharifzadeh. arXiv 2024. arXiv:2402.13653. https://arxiv.org/abs/2402.13653
    Multimodal LLM baseline for protein QA. A search snippet of the paper text says both the LLM and the protein LM are frozen and joined by gated cross-attention before each self-attention layer; I confirmed the paper and abstract but not that architectural sentence on the page I opened. Read-only.

21. **AI Mindmeld: A Latent Interconnect Protocol.** Siavash Golkar, Jake Kovalic, Shirley Ho. arXiv 2026. arXiv:2610.30215. https://arxiv.org/abs/2610.30215 (full text read at https://arxiv.org/html/2610.30215v1)
    Trains only connectors that map frozen protein and small-molecule specialists' representations into a frozen LLM's internal states (affine writes into slot tokens at several middle layers; a single mid-layer write beats an input-level write). Explicitly framed against text tool interfaces. Differs: read-only, no gate, connectors are affine maps on pooled embeddings instead of cross-attention over activations.

22. **The Bicameral Model: Bidirectional Hidden-State Coupling Between Parallel Language Models.** Cedric Flamant, Udaya Ghai, Kanna Shimizu. arXiv 2026. arXiv:2605.11167. https://arxiv.org/abs/2605.11167 (full text read at https://arxiv.org/html/2605.11167v2)
    Two frozen LMs run in lockstep and condition on each other's intermediate activations through trained translation MLPs and a learned sigmoid "suppression gate" (about 1% of parameters); compared against trained text tool-use baselines on the same frozen models. Structurally the closest match to read + write + gate with both sides frozen. Differs: the auxiliary is another language model that itself operates the tool, coupling is a gated convex mix instead of cross-attention, and the paper does not state an exact-identity guarantee when the gate is closed. Worth noting: its text tool baselines beat it on arithmetic (99.98% and 98.43% vs 95.7%) and coupling hurt GSM8K.

23. **XBridge: Entity-Grounded Latent Bridge for Heterogeneous LLM Communication.** Wooseong Yang, Wei-Chieh Huang, Weizhi Zhang, Yu Wang, Philip S. Yu, Junhyun Lee. NeurIPS 2026. arXiv:2608.11676. https://arxiv.org/abs/2608.11676
    A receiver LLM cross-attends to a sender LLM's hidden states, with discrete lexical anchors to fix entity loss in the continuous channel. LLM-to-LLM and one direction per bridge. Its "rare-token compression collapse" finding is a caution for any cross-attention read path.

24. **Skydive Duo: Bridge, Don't Swallow -- Differentiable Latent Bridging for Drift-Free Multimodality and Full-Duplex Speech.** Qize Yu, Ziteng Cui, Yue Chen, et al. arXiv 2026. arXiv:2612.27098. https://arxiv.org/abs/2612.27098 (full text read at https://arxiv.org/html/2612.27098)
    Couples a frozen LLM to a trained speech tower with zero-initialised layer-wise low-rank additive projections in both directions, with a modality switch under which the residuals vanish and text-path drift is measured as exactly zero. One experiment bridges a frozen video diffusion model to a fully frozen pi0.5 policy. Differs: the main partner network is trained, the switch is a modality flag instead of a content-dependent router, and the application is speech.

25. **Communicating Activations Between Language Model Agents.** Vignav Ramesh, Kenneth Li. ICML 2025. arXiv:2501.14082. https://arxiv.org/abs/2501.14082
    Pauses one LM at an intermediate layer and merges in another LM's activation. LLM-to-LLM, largely training-free.

26. **Cache-to-Cache: Direct Semantic Communication Between Large Language Models.** Tianyu Fu, Zihan Min, Hanling Zhang, Jichao Yan, Guohao Dai, Wanli Ouyang, Yu Wang. ICLR 2026. arXiv:2510.03215. https://arxiv.org/abs/2510.03215
    Projects and fuses one LLM's KV cache into another's with a learned gate over layers. LLM-to-LLM.

27. **Latent Collaboration in Multi-Agent Systems (LatentMAS).** Jiaru Zou, Ruizhong Qiu, Gaotang Li, et al. ICML 2026 (Spotlight). arXiv:2511.20639. https://arxiv.org/abs/2511.20639
    Training-free latent working memory shared between LLM agents. LLM-to-LLM.

28. **Enabling Agents to Communicate Entirely in Latent Space (Interlat).** Zhuoyun Du, Runze Wang, Huiyu Bai, et al. ACL 2026. arXiv:2511.09149. https://arxiv.org/abs/2511.09149
    Sends last-layer hidden states between LLM agents instead of text. LLM-to-LLM.

29. **n-Musketeers: Reinforcement Learning Shapes Collaboration Among Language Models.** Ryozo Masukawa, Sanggeon Yun, Hyunwoo Oh, et al. arXiv 2026. arXiv:2602.09173. https://arxiv.org/abs/2602.09173
    Several heterogeneous frozen small LMs are integrated through a trainable attention interface over their hidden states, and the attention acts as a router over experts. Experts are language models; one direction.

30. **Dead Weights, Live Signals: Feedforward Graphs of Frozen Language Models.** Marcus Armstrong, Navid Ayoobi, Arjun Mukherjee. arXiv 2026. arXiv:2604.08335. https://arxiv.org/abs/2604.08335
    Frozen LLMs as nodes of a graph, joined by learned linear projections injected into residual streams (17.6M trainable vs about 12B frozen). LLM-only; verifies that gradients pass through several frozen model boundaries.

31. **TokenMem: Faithful Knowledge Injection for Frozen LLMs.** Chengzhang Yu, Chenyang Zheng, Zening Lu, Yingru He, Yutong Huang, Yiming Zhang, Yue Xu, Zhanpeng Jin. arXiv 2026. arXiv:2607.22625. https://arxiv.org/abs/2607.22625
    A cross-attention channel into a frozen LLM with a small trained gating adapter that learns a layer-specific, conflict-aware injection strategy. The gate idea is close; the source is a memory store, not an expert network.

32. **Socratic Models: Composing Zero-Shot Multimodal Reasoning with Language.** Andy Zeng, Maria Attarian, Brian Ichter, et al. ICLR 2023 (S2). arXiv:2204.00598. https://arxiv.org/abs/2204.00598
    Composes frozen models purely through text. This is the text-interface baseline family that the proposed idea argues against.

## b) Model stitching and representation alignment

1. **Understanding image representations by measuring their equivariance and equivalence.** Karel Lenc, Andrea Vedaldi. arXiv 2014; Semantic Scholar lists the IJCV journal version. arXiv:1411.5908. https://arxiv.org/abs/1411.5908
   Introduces stitching layers that join the bottom of one CNN to the top of another. Origin of the stitching idea; same-modality vision networks only. (A CVPR 2015 conference version exists to my knowledge; not re-verified.)

2. **Revisiting Model Stitching to Compare Neural Representations.** Yamini Bansal, Preetum Nakkiran, Boaz Barak. NeurIPS 2021 (S2). arXiv:2106.07682. https://arxiv.org/abs/2106.07682
   Shows that frozen networks trained differently can be stitched with a simple trainable layer at small loss. Supports the feasibility of a thin trained bridge between frozen networks; same task and modality.

3. **Similarity and Matching of Neural Network Representations.** Adrián Csiszárik, Péter Kőrösi-Szabó, Ákos K. Matszangosz, Gergely Papp, Dániel Varga. NeurIPS 2021. arXiv:2110.14633. https://arxiv.org/abs/2110.14633
   Studies stitching as functional similarity and shows it can disagree with representational similarity measures.

4. **Convergent Learning: Do different neural networks learn the same representations?** Yixuan Li, Jason Yosinski, Jeff Clune, Hod Lipson, John Hopcroft. ICLR 2016. arXiv:1511.07543. https://arxiv.org/abs/1511.07543
   Early evidence for feature correspondence across independently trained networks.

5. **Similarity of Neural Network Representations Revisited (CKA).** Simon Kornblith, Mohammad Norouzi, Honglak Lee, Geoffrey Hinton. ICML 2019. arXiv:1905.00414. https://arxiv.org/abs/1905.00414
   Standard similarity index; useful for choosing which expert layer to read.

6. **Relative representations enable zero-shot latent space communication.** Luca Moschella, Valentino Maiorca, Marco Fumero, Antonio Norelli, Francesco Locatello, Emanuele Rodolà. ICLR 2023 (notable top 5%). arXiv:2209.15430. https://arxiv.org/abs/2209.15430
   Anchor-relative coordinates allow zero-shot stitching of separately trained encoders and decoders.

7. **Latent Space Translation via Semantic Alignment.** Valentino Maiorca, Luca Moschella, Antonio Norelli, Marco Fumero, Francesco Locatello, Emanuele Rodolà. NeurIPS 2023. arXiv:2311.00664. https://arxiv.org/abs/2311.00664
   Closed-form translation between latent spaces for stitching without training.

8. **Stitchable Neural Networks.** Zizheng Pan, Jianfei Cai, Bohan Zhuang. CVPR 2023 (Highlight). arXiv:2302.06586. https://arxiv.org/abs/2302.06586
   Stitches pretrained model families at many points to trade accuracy for compute.

9. **The Platonic Representation Hypothesis.** Minyoung Huh, Brian Cheung, Tongzhou Wang, Phillip Isola. ICML 2024 (S2). arXiv:2405.07987. https://arxiv.org/abs/2405.07987
   Argues that representations across models and modalities converge. A conceptual argument for why a small bridge between an expert and an LLM might suffice.

10. **Harnessing the Universal Geometry of Embeddings (vec2vec).** Rishi Jha, Collin Zhang, Vitaly Shmatikov, John X. Morris. NeurIPS 2025 (S2). arXiv:2505.12540. https://arxiv.org/abs/2505.12540
    Unsupervised translation between text-embedding spaces of different models.

11. **Transferring Linear Features Across Language Models With Model Stitching.** Alan Chen, Jack Merullo, Alessandro Stolfo, Ellie Pavlick. NeurIPS 2025 (S2). arXiv:2506.06609. https://arxiv.org/abs/2506.06609
    Affine maps between residual streams of different LMs transfer SAE features and steering vectors. LLM-to-LLM.

12. **Revisiting Model Stitching In the Foundation Model Era.** Zheda Mai, Ke Zhang, Fu-En Wang, et al. CVPR 2026. arXiv:2603.12433. https://arxiv.org/abs/2603.12433
    Stitches heterogeneous vision foundation models that differ in data, objective and modality mix. Vision-only.

None of the stitching papers above stitches a non-language task expert into the middle of an LLM. Item a.13 (Pang et al.) is the nearest "one model as a layer of another" precedent, in the reverse direction.

## c) LLMs reading activations

1. **Patchscopes: A Unifying Framework for Inspecting Hidden Representations of Language Models.** Asma Ghandeharioun, Avi Caciularu, Adam Pearce, Lucas Dixon, Mor Geva. ICML 2024. arXiv:2401.06102. https://arxiv.org/abs/2401.06102
   Patches hidden states into another forward pass so the LM explains them in text. Source and reader are both LMs; no training of a bridge to a foreign network.

2. **SelfIE: Self-Interpretation of Large Language Model Embeddings.** Haozhe Chen, Carl Vondrick, Chengzhi Mao. ICML 2024 (S2). arXiv:2403.10949. https://arxiv.org/abs/2403.10949
   An LLM interprets its own embeddings by re-injecting them. Self-reading only.

3. **LatentQA: Teaching LLMs to Decode Activations Into Natural Language.** Alexander Pan, Lijie Chen, Jacob Steinhardt. ICLR 2026. arXiv:2412.08686. https://arxiv.org/abs/2412.08686
   Fine-tunes a decoder LLM to answer questions about a target LLM's activations, and uses the decoder's gradients to steer the target. Has both read and a form of write, but the target is an LLM (a copy of the decoder), and the decoder is fine-tuned.

4. **Activation Oracles: Training and Evaluating LLMs as General-Purpose Activation Explainers.** Adam Karvonen, James Chua, Clément Dumas, et al. arXiv 2025. arXiv:2512.15674. https://arxiv.org/abs/2512.15674
   Scales LatentQA-style training into general activation explainers. Target activations are from LLMs.

5. **Eliciting Latent Predictions from Transformers with the Tuned Lens.** Nora Belrose, Igor Ostrovsky, Lev McKinney, Zach Furman, Logan Smith, Danny Halawi, Stella Biderman, Jacob Steinhardt. arXiv 2023. arXiv:2303.08112. https://arxiv.org/abs/2303.08112
   Trained affine probes decode intermediate layers into vocabulary space. Same-model decoding.

6. **Natural Language Descriptions of Deep Visual Features (MILAN).** Evan Hernandez, Sarah Schwettmann, David Bau, Teona Bagashvili, Antonio Torralba, Jacob Andreas. ICLR 2022. arXiv:2201.11114. https://arxiv.org/abs/2201.11114
   Generates language descriptions of neurons in vision networks from their top-activating image regions. A language model describing a non-LLM network, but through exemplars, not by reading activations in a forward pass.

7. **A Multimodal Automated Interpretability Agent (MAIA).** Tamar Rott Shaham, Sarah Schwettmann, Franklin Wang, Achyuta Rajaram, Evan Hernandez, Jacob Andreas, Antonio Torralba. arXiv 2024. arXiv:2404.14394. https://arxiv.org/abs/2404.14394
   A VLM agent runs experiments on other vision models through tools. This is the tool-interface version of "LLM understands another network".

8. **Acquisition of Chess Knowledge in AlphaZero.** Thomas McGrath, Andrei Kapishnikov, Nenad Tomašev, Adam Pearce, Demis Hassabis, Been Kim, Ulrich Paquet, Vladimir Kramnik. PNAS (S2), 2022; arXiv 2021. arXiv:2111.09259. https://arxiv.org/abs/2111.09259
   Probes show human chess concepts are linearly decodable from AlphaZero activations. Evidence that a game expert's hidden activations carry more than its move output; no language model involved.

9. **Bridging the Human-AI Knowledge Gap: Concept Discovery and Transfer in AlphaZero.** Lisa Schut, Nenad Tomasev, Tom McGrath, Demis Hassabis, Ulrich Paquet, Been Kim. arXiv 2023. arXiv:2310.16410. https://arxiv.org/abs/2310.16410
   Extracts novel concept vectors from AlphaZero and teaches them to grandmasters. No LLM.

10. **Bridging the Gap between Expert and Language Models: Concept-guided Chess Commentary Generation and Evaluation.** Jaechang Kim, Jinmin Goh, Inseok Hwang, Jaewoong Cho, Jungseul Ok. NAACL 2025. arXiv:2410.20811. https://arxiv.org/abs/2410.20811
    Extracts concept scores from a chess expert model and passes them to an LLM as text to guide commentary. The expert's internals inform the LLM, but through a verbal channel.

11. **Language Models that Play Chess and Explain Their Moves (Queen).** Adithya Bhaskar, Jeffrey Cheng, Danqi Chen. arXiv 2026. arXiv:2610.03695. https://arxiv.org/abs/2610.03695 (full text read at https://arxiv.org/html/2610.03695)
    A Leela (Lc0) encoder is joined to SmolLM3-3B by Flamingo-style gated cross-attention (tanh gate, zero-init, about 470M bridge parameters); in the domain-adaptation stage both models are frozen and only the bridge and new token embeddings are trained on a QA curriculum that extracts chess concepts from the encoder's states. The authors say the recipe applies to any domain with a "silent expert encoder". This is the closest existing READ path for a non-LLM game expert. Differs: the LM decoder is trained in the later distillation stage, moves are emitted by the LM as text, nothing is written back into Leela, and the gates are static scalars.

12. **Exploring Collaboration between a language and a non-language agent (LLAMIA).** Harini S I, Somesh Singh, Yaman K Singla, Rajiv Ratn Shah, David Doermann, Balaji Krishnamurthy. EMNLP 2026. arXiv:2609.00474. https://arxiv.org/abs/2609.00474 (full text read at https://arxiv.org/html/2609.00474)
    "Latent state internalization": a 3-layer MLP projects the penultimate-layer state of a frozen Lc0 network into 32 state tokens in the LLM's input, compared head to head with a verbalized tool-call variant of the same model; reports a persistent "verbalization debt". This is the closest existing version of the latent-versus-tool-calling experiment with a non-LLM expert. Differs: input-token injection instead of mid-layer cross-attention, the LLM is trained in stage 2, no write into the chess net, and whether to consult the expert is a tool-call action learned by RL instead of a gate in the residual stream.

## d) Activation steering, and language-conditioned modulation of policies and vision nets

Steering inside LLMs:

1. **Steering Language Models With Activation Engineering (ActAdd; arXiv v1 title: "Activation Addition: Steering Language Models Without Optimization").** Alexander Matt Turner, Lisa Thiergart, Gavin Leech, David Udell, Juan J. Vazquez, Ulisse Mini, Monte MacDiarmid. arXiv 2023. arXiv:2308.10248. https://arxiv.org/abs/2308.10248
   Adds a difference-of-activations vector to the residual stream at inference. Fixed vectors inside one LLM; no cross-network write. Note: "Steering GPT-2-XL by adding an activation vector" is the title of the earlier blog post by the same group, which I did not open (see UNVERIFIED).

2. **Representation Engineering: A Top-Down Approach to AI Transparency.** Andy Zou, Long Phan, Sarah Chen, et al. arXiv 2023. arXiv:2310.01405. https://arxiv.org/abs/2310.01405
   Reads and controls high-level concepts through population-level representation directions.

3. **Steering Llama 2 via Contrastive Activation Addition.** Nina Panickssery, Nick Gabrieli, Julian Schulz, Meg Tong, Evan Hubinger, Alexander Matt Turner. ACL 2024 (S2). arXiv:2312.06681. https://arxiv.org/abs/2312.06681
   Mean-difference steering vectors from contrastive prompt pairs.

4. **Function Vectors in Large Language Models.** Eric Todd, Millicent L. Li, Arnab Sen Sharma, Aaron Mueller, Byron C. Wallace, David Bau. ICLR 2024. arXiv:2310.15213. https://arxiv.org/abs/2310.15213
   Compact vectors that trigger a task when added to hidden states.

5. **In-Context Learning Creates Task Vectors.** Roee Hendel, Mor Geva, Amir Globerson. Findings of EMNLP 2023. arXiv:2310.15916. https://arxiv.org/abs/2310.15916

6. **Inference-Time Intervention: Eliciting Truthful Answers from a Language Model.** Kenneth Li, Oam Patel, Fernanda Viégas, Hanspeter Pfister, Martin Wattenberg. NeurIPS 2023 (spotlight). arXiv:2306.03341. https://arxiv.org/abs/2306.03341

7. **Plug and Play Language Models: A Simple Approach to Controlled Text Generation.** Sumanth Dathathri, Andrea Madotto, Janice Lan, Jane Hung, Eric Frank, Piero Molino, Jason Yosinski, Rosanne Liu. ICLR 2020. arXiv:1912.02164. https://arxiv.org/abs/1912.02164
   Steers a frozen LM's activations with gradients from a small attribute model.

Language-conditioned modulation of non-language networks:

8. **FiLM: Visual Reasoning with a General Conditioning Layer.** Ethan Perez, Florian Strub, Harm de Vries, Vincent Dumoulin, Aaron Courville. AAAI 2018. arXiv:1709.07871. https://arxiv.org/abs/1709.07871
   Per-channel affine modulation of a vision network conditioned on language. The canonical form of the WRITE path; here the modulated network is trained jointly.

9. **Modulating early visual processing by language.** Harm de Vries, Florian Strub, Jérémie Mary, Hugo Larochelle, Olivier Pietquin, Aaron Courville. NIPS 2017. arXiv:1707.00683. https://arxiv.org/abs/1707.00683
   Conditional batch norm: a language embedding modulates a pretrained ResNet's normalisation parameters while the ResNet weights stay fixed. The earliest close precedent for writing language into a frozen pretrained vision network's activations.

10. **Gated-Attention Architectures for Task-Oriented Language Grounding.** Devendra Singh Chaplot, Kanthashree Mysore Sathyendra, Rama Kumar Pasumarthi, Dheeraj Rajagopal, Ruslan Salakhutdinov. AAAI 2018. arXiv:1706.07230. https://arxiv.org/abs/1706.07230
    Multiplicative language gating of a policy's conv features in RL. Policy trained end to end.

11. **BabyAI: A Platform to Study the Sample Efficiency of Grounded Language Learning.** Maxime Chevalier-Boisvert, Dzmitry Bahdanau, Salem Lahlou, Lucas Willems, Chitwan Saharia, Thien Huu Nguyen, Yoshua Bengio. ICLR 2019. arXiv:1810.08272. https://arxiv.org/abs/1810.08272
    Language-conditioned RL benchmark whose baseline agents use FiLM conditioning.

12. **A Survey of Reinforcement Learning Informed by Natural Language.** Jelena Luketina, Nantas Nardelli, Gregory Farquhar, Jakob Foerster, Jacob Andreas, Edward Grefenstette, Shimon Whiteson, Tim Rocktäschel. IJCAI 2019. arXiv:1906.03926. https://arxiv.org/abs/1906.03926

13. **BC-Z: Zero-Shot Task Generalization with Robotic Imitation Learning.** Eric Jang, Alex Irpan, Mohi Khansari, Daniel Kappler, Frederik Ebert, Corey Lynch, Sergey Levine, Chelsea Finn. CoRL 2021. arXiv:2202.02005. https://arxiv.org/abs/2202.02005
    Language-conditioned visuomotor policy trained end to end.

14. **RT-1: Robotics Transformer for Real-World Control at Scale.** Anthony Brohan, Noah Brown, Justice Carbajal, et al. Robotics: Science and Systems (S2), 2023. arXiv:2212.06817. https://arxiv.org/abs/2212.06817
    Language-conditioned robot policy (FiLM-conditioned image tokeniser, to my knowledge of the paper). Trained end to end.

15. **Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet).** Lvmin Zhang, Anyi Rao, Maneesh Agrawala. ICCV 2023 (S2). arXiv:2302.05543. https://arxiv.org/abs/2302.05543
    A trainable side branch adds zero-initialised residuals into a frozen network, so the frozen model is unchanged at initialisation. The general pattern for WRITE into a frozen network; UniMaia applies it to chess.

Steering a frozen policy or game network through its activations:

16. **Understanding and Controlling a Maze-Solving Policy Network.** Ulisse Mini, Peli Grietzer, Mrinank Sharma, Austin Meek, Monte MacDiarmid, Alexander Matt Turner. arXiv 2023. arXiv:2310.08043. https://arxiv.org/abs/2310.08043
    Hand-designed activation edits retarget a pretrained CNN RL policy's goal. Shows a frozen CNN policy can be controlled through its hidden channels; no language, no learned projection.

17. **Emergent World Models and Latent Variable Estimation in Chess-Playing Language Models.** Adam Karvonen. Conference on Language Modeling (COLM) 2024. arXiv:2403.15498. https://arxiv.org/abs/2403.15498
    Derives a player-skill vector from a chess-playing GPT and adds it to activations, raising win rate by up to 2.6x. Direct precedent for changing playing strength by activation addition; the model is a character-level GPT, the vector is fixed, and there is no language instruction.

18. **Evidence of Learned Look-Ahead in a Chess-Playing Neural Network.** Erik Jenner, Shreyas Kapur, Vasil Georgiev, Cameron Allen, Scott Emmons, Stuart Russell. NeurIPS 2024 (S2). arXiv:2406.00877. https://arxiv.org/abs/2406.00877
    Activation patching and probes in Leela show future-move information in hidden states. Supports reading more than the output from a chess net.

19. **The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network.** Elias Sandmann, Sebastian Lapuschkin, Wojciech Samek. NeurIPS 2026 (oral, per arXiv comment). arXiv:2508.21380. https://arxiv.org/abs/2508.21380
    Logit-lens style layer readouts and concept steering vectors in Leela; a search summary reports per-layer playing strength from about 350 Elo at the embedding to 2,268 for the full network. Relevant to both where to read and how strength varies with depth. I verified the paper, not that specific number.

20. **Mechanistic interpretability for steering vision-language-action models.** Bear Häon, Kaylene Stocking, Ian Chuang, Claire Tomlin. CoRL 2025. arXiv:2509.00328. https://arxiv.org/abs/2509.00328
    Finds semantic directions (speed, direction) in VLA feed-forward activations and steers robot behaviour at inference without training. Fixed directions inside a VLA, not a learned language-to-activation map.

21. **Steering Frozen Vision-Language-Action Policies via Training-Free Instruction Write-Back.** Yu-Fan Lin, Chih-Chung Hsu, Xin Li, Ming-Ching Chang. arXiv 2026. arXiv:2612.14234. https://arxiv.org/abs/2612.14234
    Amplifies the instruction-dependent signal in the image keys and values read by a frozen VLA's action expert. A training-free write into a frozen policy, within one model.

22. **Behavioral Steering of Vision-Language-Action Models in the Low-Parameter Regime.** James Tcheng, Feiyu Gavin Zhu. NeurIPS 2026 RoboPAD Workshop. arXiv:2611.00522. https://arxiv.org/abs/2611.00522
    Steers the execution style of a frozen OpenVLA-OFT policy with 8 to 384 trainable parameters. Evidence that style control of a frozen policy needs very few parameters; not language-driven.

23. **UniMaia: Steering Chess Policies with Language for Human-like Play.** Sherman Siu, Lesley Istead. arXiv 2026. arXiv:2605.27767. https://arxiv.org/abs/2605.27767 (full text read at https://arxiv.org/html/2605.27767)
    Adapts a frozen Lc0-based policy with a LoRA-tuned ChessGPT text encoder and a ControlNet-style branch whose zero-initialised projections add residuals to the frozen backbone; prompts control openings and player strength. This is the closest existing WRITE path: natural language changes a frozen chess policy's strength through residual modulation. Differs: no LLM reads the chess net or generates text, no gate, the conditioning branch is a sizeable trained network, and control degrades below about 600 Elo.

24. **CHSM8: A Chess Transformer that Follows Natural-Language Style Prompts.** Ilia Badanin. arXiv 2026. arXiv:2610.25356. https://arxiv.org/abs/2610.25356
    Free-text style prompts condition a chess transformer through gated cross-attention to a frozen text encoder, followed by DPO. Differs: the chess model itself is fine-tuned; language to policy only.

## e) LLMs combined with game-playing or control experts

1. **Amortized Planning with Large-Scale Transformers: A Case Study on Chess (v1 title: "Grandmaster-Level Chess Without Search").** Anian Ruoss, Grégoire Delétang, Sourabh Medapati, et al. NeurIPS 2024 (S2). arXiv:2402.04494. https://arxiv.org/abs/2402.04494
   A transformer trained on Stockfish annotations plays at grandmaster level without search. A candidate frozen expert; no language interface.

2. **ChessGPT: Bridging Policy Learning and Language Modeling.** Xidong Feng, Yicheng Luo, Ziyan Wang, et al. NeurIPS 2023. arXiv:2306.09200. https://arxiv.org/abs/2306.09200
   Trains language and policy jointly on chess games and text. One trained model, not two frozen ones.

3. **Human-level play in the game of Diplomacy by combining language models with strategic reasoning (Cicero).** Meta Fundamental AI Research Diplomacy Team (FAIR), Anton Bakhtin, Noam Brown, Emily Dinan, et al. Science 378(6624):1067-1074, 2022. DOI 10.1126/science.ade9097. Verified at https://api.crossref.org/works/10.1126/science.ade9097
   A planning module produces intents that condition a dialogue model, with filters. Language and strategy are coupled through explicit intents, not hidden activations.

4. **Do As I Can, Not As I Say: Grounding Language in Robotic Affordances (SayCan).** Michael Ahn, Anthony Brohan, Noah Brown, et al. CoRL 2022 (S2). arXiv:2204.01691. https://arxiv.org/abs/2204.01691
   LLM skill scores are multiplied by learned value functions. Output-level combination.

5. **RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control.** Anthony Brohan, Noah Brown, Justice Carbajal, et al. CoRL 2023 (S2). arXiv:2307.15818. https://arxiv.org/abs/2307.15818
   Actions as text tokens in a co-fine-tuned VLM. One fine-tuned model.

6. **OpenVLA: An Open-Source Vision-Language-Action Model.** Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, et al. CoRL 2024 (S2). arXiv:2406.09246. https://arxiv.org/abs/2406.09246

7. **PaLM-E: An Embodied Multimodal Language Model.** Danny Driess, Fei Xia, Mehdi S. M. Sajjadi, et al. ICML 2023 (S2). arXiv:2303.03378. https://arxiv.org/abs/2303.03378
   Injects continuous sensor encodings into an LLM's token stream. Read of raw observations, not of a pretrained expert's policy representations.

8. **A Generalist Agent (Gato).** Scott Reed, Konrad Zolna, Emilio Parisotto, et al. TMLR 2022. arXiv:2205.06175. https://arxiv.org/abs/2205.06175

9. **pi_0: A Vision-Language-Action Flow Model for General Robot Control.** Kevin Black, Noah Brown, Danny Driess, et al. arXiv 2024. arXiv:2410.24164. https://arxiv.org/abs/2410.24164
   A VLM backbone plus a separate "action expert" that attends to it. Architecturally an LLM coupled to an expert through attention, but the expert is trained with the system, not a pre-existing frozen network.

10. **VLA-Adapter: An Effective Paradigm for Tiny-Scale Vision-Language-Action Model.** Yihao Wang, Pengxiang Ding, Lingxiao Li, et al. arXiv 2025. arXiv:2509.09372. https://arxiv.org/abs/2509.09372
    A light policy module with "Bridge Attention" injects VLM conditions into the action space, and works with a frozen VLM. The policy is trained.

11. **Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm (AlphaZero).** David Silver, Thomas Hubert, Julian Schrittwieser, et al. arXiv 2017. arXiv:1712.01815. https://arxiv.org/abs/1712.01815

12. **Aligning Superhuman AI with Human Behavior: Chess as a Model System (Maia).** Reid McIlroy-Young, Siddhartha Sen, Jon Kleinberg, Ashton Anderson. KDD 2020. arXiv:2006.01855. https://arxiv.org/abs/2006.01855
    Separate networks trained per rating band to predict human moves. Strength control by training a model per level.

13. **Maia-2: A Unified Model for Human-AI Alignment in Chess.** Zhenwei Tang, Difan Jiao, Reid McIlroy-Young, Jon Kleinberg, Siddhartha Sen, Ashton Anderson. NeurIPS 2024. arXiv:2409.20553. https://arxiv.org/abs/2409.20553
    One model with a skill-aware attention mechanism conditioned on player rating. Skill conditioning is trained into the network; no language.

14. **Human-aligned Chess with a Bit of Search (Allie).** Yiming Zhang, Athul Paul Jacob, Vivian Lai, Daniel Fried, Daphne Ippolito. arXiv 2024. arXiv:2410.03893. https://arxiv.org/abs/2410.03893
    Human-like, skill-calibrated chess from a transformer trained on human games plus adaptive search.

15. **Designing Skill-Compatible AI: Methodologies and Frameworks in Chess.** Karim Hamade, Reid McIlroy-Young, Siddhartha Sen, Jon Kleinberg, Ashton Anderson. ICLR 2024. arXiv:2405.05066. https://arxiv.org/abs/2405.05066

16. **Strength Estimation and Human-Like Strength Adjustment in Games.** Chun Jung Chen, Chung-Chin Shih, Ti-Rong Wu. ICLR 2025. arXiv:2502.17109. https://arxiv.org/abs/2502.17109
    A strength estimator guides search to play at a target rank in Go and chess. Strength control through search, not through activations or language.

17. **Improving Chess Commentaries by Combining Language Models with Symbolic Reasoning Engines.** Andrew Lee, David Wu, Emily Dinan, Mike Lewis. arXiv 2022. arXiv:2212.08195. https://arxiv.org/abs/2212.08195
    Engine outputs are fed to an LM to ground commentary. The tool-style baseline for chess explanation.

18. **Mastering Board Games by External and Internal Planning with Language Models.** John Schultz, Jakub Adamek, Matej Jusup, et al. arXiv 2024. arXiv:2412.12119. https://arxiv.org/abs/2412.12119
    An LM trained as a world model and value function plans with or without external search and reaches grandmaster-level chess. Capability is trained into the LM.

19. **Grounded Chess Reasoning in Language Models via Master Distillation (C1).** Zhenwei Tang, Qianfeng Wen, Seth Grief-Albert, Yahya Elgabra, Blair Yang, Honghua Dong, Ashton Anderson. arXiv 2026. arXiv:2603.20510. https://arxiv.org/abs/2603.20510
    Distils engine answers and verbalised reasoning into a small LM. Distillation, not coupling.

20. **Dyad: Extending Large Language Models with Native Typed Decision-Making.** Yundaichuan Zhan, Weishi Wang, Wenbiao Liu, Daniel Dahlmeier, Chengwei Qin, Juncheng Li, Fredrik D. Johansson, Zhongqi Yue. arXiv 2026. arXiv:2609.36116. https://arxiv.org/abs/2609.36116
    Adds an action encoder scored against the LLM's internal state; one setting keeps the LLM frozen. The added module is trained, not a pre-existing expert.

Queen (c.11), LLAMIA (c.12) and UniMaia (d.23) also belong here and are the most relevant entries in this area.

## f) Routing and gating

1. **Adaptive Mixtures of Local Experts.** Robert A. Jacobs, Michael I. Jordan, Steven J. Nowlan, Geoffrey E. Hinton. Neural Computation 3(1):79-87, 1991. DOI 10.1162/neco.1991.3.1.79. Verified at https://api.crossref.org/works/10.1162/neco.1991.3.1.79
   The original gating network over expert networks. Experts and gate are trained together.

2. **Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.** Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, Jeff Dean. ICLR 2017 (S2). arXiv:1701.06538. https://arxiv.org/abs/1701.06538

3. **Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.** William Fedus, Barret Zoph, Noam Shazeer. JMLR (per arXiv comment); arXiv 2021. arXiv:2101.03961. https://arxiv.org/abs/2101.03961
   MoE routers choose among homogeneous, jointly trained FFN experts. The proposed gate instead chooses between "no expert" and one heterogeneous frozen expert.

4. **AdapterFusion: Non-Destructive Task Composition for Transfer Learning.** Jonas Pfeiffer, Aishwarya Kamath, Andreas Rücklé, Kyunghyun Cho, Iryna Gurevych. EACL 2021. arXiv:2005.00247. https://arxiv.org/abs/2005.00247
   Learned attention over frozen task adapters.

5. **ReZero is All You Need: Fast Convergence at Large Depth.** Thomas Bachlechner, Bodhisattwa Prasad Majumder, Huanru Henry Mao, Garrison W. Cottrell, Julian McAuley. UAI 2021 (S2). arXiv:2003.04887. https://arxiv.org/abs/2003.04887
   Zero-initialised residual scalars; the origin of the zero-init gate used by Flamingo and LLaMA-Adapter.

6. **LoRA: Low-Rank Adaptation of Large Language Models.** Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen. ICLR 2022 (S2). arXiv:2106.09685. https://arxiv.org/abs/2106.09685
   Zero-init low-rank update so the adapted model starts identical to the base.

7. **Toolformer: Language Models Can Teach Themselves to Use Tools.** Timo Schick, Jane Dwivedi-Yu, Roberto Dessì, Roberta Raileanu, Maria Lomeli, Luke Zettlemoyer, Nicola Cancedda, Thomas Scialom. NeurIPS 2023 (S2). arXiv:2302.04761. https://arxiv.org/abs/2302.04761
   The LM learns when to emit API-call tokens. The decision is made in token space and the tool returns text.

8. **ToolkenGPT: Augmenting Frozen Language Models with Massive Tools via Tool Embeddings.** Shibo Hao, Tianyang Liu, Zhen Wang, Zhiting Hu. NeurIPS 2023 (oral). arXiv:2305.11554. https://arxiv.org/abs/2305.11554
   Frozen LLM; each tool is a learned output embedding, so "when to call" is a next-token decision from the hidden state. Results still return as text.

9. **Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.** Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, Hannaneh Hajishirzi. ICLR 2024 (S2). arXiv:2310.11511. https://arxiv.org/abs/2310.11511
   Reflection tokens decide when to retrieve. LM is fine-tuned.

10. **Active Retrieval Augmented Generation (FLARE).** Zhengbao Jiang, Frank F. Xu, Luyu Gao, et al. EMNLP 2023. arXiv:2305.06983. https://arxiv.org/abs/2305.06983
    Retrieves when upcoming-token confidence is low.

11. **Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity.** Soyeong Jeong, Jinheon Baek, Sukmin Cho, Sung Ju Hwang, Jong C. Park. NAACL 2024. arXiv:2403.14403. https://arxiv.org/abs/2403.14403
    A separate classifier routes queries to no, single-step or multi-step retrieval.

12. **Adaptive Tool Use in Large Language Models with Meta-Cognition Trigger (MeCo).** Wenjun Li, Dexun Li, Kuicai Dong, et al. ACL 2025. arXiv:2502.12961. https://arxiv.org/abs/2502.12961
    A probe on internal representations decides whether a tool is needed, without fine-tuning. A hidden-state gate for tool use; the tool itself stays external and textual.

13. **LLM Agents Already Know When to Call Tools -- Even Without Reasoning (When2Tool, Probe&Prefill).** Chung-En Sun, Linbo Liu, Ge Yan, Zimo Wang, Tsui-Wei Weng. NeurIPS 2026. arXiv:2605.09252. https://arxiv.org/abs/2605.09252
    Tool necessity is linearly decodable from pre-generation hidden states (AUROC 0.89 to 0.96 on six models). Direct evidence that a gate computed from the residual stream is learnable.

14. **RouteLLM: Learning to Route LLMs with Preference Data.** Isaac Ong, Amjad Almahairi, Vincent Wu, Wei-Lin Chiang, Tianhao Wu, Joseph E. Gonzalez, M Waleed Kadous, Ion Stoica. arXiv 2024. arXiv:2406.18665. https://arxiv.org/abs/2406.18665

15. **FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance.** Lingjiao Chen, Matei Zaharia, James Zou. TMLR (S2); arXiv 2023. arXiv:2305.05176. https://arxiv.org/abs/2305.05176
    Query-level routing and cascades between whole models.

16. **OccamLLM: Fast and Exact Language Model Arithmetic in a Single Step.** Owen Dugan, Donato Manuel Jimenez Beneto, Charlotte Loh, Zhuo Chen, Rumen Dangovski, Marin Soljačić. NeurIPS 2024 (S2). arXiv:2406.06576. https://arxiv.org/abs/2406.06576 (full text read at https://arxiv.org/html/2406.06576)
    The LLM is frozen; a trained decoder reads its hidden states and sets the weights of a symbolic OccamNet, and a separately trained "switch" on the hidden states decides per token whether the output comes from OccamNet or the LLM. This is WRITE + GATE from a frozen LLM's hidden states, benchmarked against a code interpreter. Differs: the module is a configurable symbolic net, not a pretrained expert with its own activations; there is no READ back into the residual stream (the result replaces the output token).

17. **CoLT: Reasoning with Chain of Latent Tool Calls.** Fangwei Zhu, Zhifang Sui. arXiv 2026. arXiv:2602.04246. https://arxiv.org/abs/2602.04246
    Hidden states of seed tokens are passed to a smaller external model as a "latent tool call". The external model is a trained decoder for reasoning steps, not a domain expert.

Gates in Flamingo (a.2), LLaMA-Adapter (a.7), TokenMem (a.31), the Bicameral Model (a.22), GILL's decision module (a.14) and Skydive Duo's modality switch (a.24) also belong to this area.

## g) An LLM editing or generating another network's weights

### Does the "MIT paper where a frontier LLM edits a small Qwen by hand" exist?

Yes, with two corrections: it is a research blog post, not a paper (I found no arXiv version by the authors, and the post mentions none), and the editing is done by an LLM with a Python workspace, not by a person.

**Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights.** Rikiya Takehi*, Jayden Teoh*, Alex Zhang, Omar Khattab (MIT CSAIL; * equal contribution). Blog post, 2 November 2026, with a "Response to Comments" section added 12 November 2026. https://rikiyat.github.io/blog/weight-space-programming/ (opened). Secondary coverage opened: https://venturebeat.com/technology/like-gene-editing-for-neural-networks-mit-researchers-used-gpt-6-astra-to-edit-qwens-open-weights-directly-boosting-math-performance

What the post claims, as I read it:

- Editor: GPT-6 Astra. Target: Qwen3.5-0.8B with thinking on. No gradient descent and no training. The editor had a Python kernel over the weights (no GPU), practice problems from GSM8K and MATH (not the test sets), and a budget of 10, 25 or 50 forward passes.
- The edit: Astra traced reasoning loops to one direction written by the MLPs of layers 15 and 19 and subtracted it from 64 output columns in each. That is 131,072 weights, about 0.016% of the model.
- Reported results at the 50-forward-pass budget: MATH-500 7.9% to 48.1%; GSM8K 13.8% to 67.1%; IFEval 21.0% to 62.3%; share of MATH-500 answers hitting the 32,768-token limit 93.0% to 33.1%. At 10 and 25 passes the gains were small.
- The authors' own caveats: the gain is repair of a looping failure, not new mathematical ability; the same approach on Gemma 3 270M (which rarely loops) moved MATH-500 from 6.8% to at most 7.7%; the Qwen gains apply with thinking on, and turning thinking off raises the base score; a sycophancy-identification task failed from weights alone.
- Other experiments in the post: identifying which game small PPO networks play from raw weights, repairing a small driving controller, and writing MinAtar and 9x9 Go networks from scratch.

So "improves a math benchmark substantially" is accurate as a reported number, and "by hand" is a loose description of gradient-free, LLM-driven direct weight edits. The improvement is mostly the removal of a degenerate looping behaviour.

Independent follow-ups (all verified on arXiv; none peer reviewed as far as the pages show):

1. **How Much of a Weight-Space Edit's Gain Does an Inference Configuration Recover? A Preregistered Check on Qwen3.5-0.8B.** Theodore O. Cochran. arXiv 2026. arXiv:2612.05890. https://arxiv.org/abs/2612.05890
   Reproduces both thinking-on scores, then shows the unedited model with thinking off reaches 43.4% on MATH-500, recovering 82% of the gap; the edited thinking-on model keeps a 7.85-point advantage at 5.9x the tokens.

2. **A Bias in Disguise: Tiny Gradient Edits Stop a Small Language Model's Thinking Loops and Complement a Frontier Model's Weight Edit.** Hussamuddin Syed. arXiv 2026. arXiv:2611.33133. https://arxiv.org/abs/2611.33133
   Supplies the missing gradient baseline: fine-tuning 140 to 139,750 weights for minutes reaches 39.0 to 45.5% at a 4k-token budget, and the effect equals adding three fixed vectors to the residual stream. Reproduces the Astra edit at 52.1% and finds the two edits complementary (62.2% combined). Relevant to this project because it reduces the weight edit to an activation-steering vector.

3. **Extinguishing the Sparks of Weight-Space Programming: What Frontier LLMs Actually Do When They Read and Edit Neural Network Weights.** Laven Srivastava, Harsh Nandwani. arXiv 2026. arXiv:2612.07194. https://arxiv.org/abs/2612.07194
   Counterfactual controls show the editors identify networks from recognisable weight patterns even when behaviour has changed; characterises the Qwen intervention as activation-guided directional ablation with iterative evaluation (not independently reproduced by them).

4. **Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations.** Junru Hu, Cheng Tang, Wei Li, Hongze Zhu, Chun-Mei Feng, Qi Zhang, Yirong Chen, Ming Hu. arXiv 2026. arXiv:2611.09382. https://arxiv.org/abs/2611.09382
   16 editing trajectories on Qwen3.5-0.8B and 9B across seven benchmarks; in 6 of 16 the editor kept the original weights because gains could not be validated.

5. **Can LLMs Debug Robots by Editing Their Weights?** Jusheng Zhang, Keze Wang, Liang Lin. arXiv 2026. arXiv:2611.09376. https://arxiv.org/abs/2611.09376
   GPT-6 Astra edits 65 token-embedding rows of pi_0.5 and raises held-out paraphrase success from 86.3% to 92.0%; 12 of 13 further sessions were declined by the editor. The authors conclude "precise lexical repair, not general acquisition of missing robot capabilities".

6. **WeightBench: Evaluating Language Models as Weight-Space Programmers.** Aayush Marasini, Barsat Khadka, Nick Rahimi. arXiv 2026. arXiv:2611.18553. https://arxiv.org/abs/2611.18553 (metadata only)

7. **Replicating and Extending Weight-Space Programming: Frontier LLMs Compile Programs into Weights and Read Input Layers.** Roksana Goworek, Alexander Hickey, Federico Nanni, Martin O'Reilly. arXiv 2026. arXiv:2611.21449. https://arxiv.org/abs/2611.21449 (metadata only)

8. **Can an LLM Actually Reason and Program about Neural Network's Weights or is it just memorization on steroids? Exploring "Weight-Space Programming".** Nazmus Sakib Ahmed. arXiv 2026. arXiv:2611.08070. https://arxiv.org/abs/2611.08070 (metadata only)

Relation to this project: weight-space programming changes a network's parameters offline. The proposed bridge leaves both networks' weights untouched and changes activations at run time, per input, under a gate. They are different mechanisms, and the Syed result suggests the celebrated Qwen edit is expressible as an activation-level intervention anyway.

### Other verified work on generating or editing weights

9. **Self-Adapting Language Models (SEAL).** Adam Zweiger, Jyothish Pari, Han Guo, Ekin Akyürek, Yoon Kim, Pulkit Agrawal. NeurIPS 2025 (S2). arXiv:2506.10943. https://arxiv.org/abs/2506.10943
   MIT. The LLM generates its own fine-tuning data and update directives ("self-edits"), which are applied by gradient updates and reinforced by downstream performance. The model edits itself through training, not by direct weight writes.

10. **Text-to-LoRA: Instant Transformer Adaption.** Rujikorn Charakorn, Edoardo Cetin, Yujin Tang, Robert Tjarko Lange. ICML 2025. arXiv:2506.06105. https://arxiv.org/abs/2506.06105
    A hypernetwork emits a LoRA from a task description in one forward pass.

11. **Drag-and-Drop LLMs: Zero-Shot Prompt-to-Weights.** Zhiyuan Liang, Dongwen Tang, Yuhao Zhou, et al. NeurIPS 2025 (S2). arXiv:2506.16406. https://arxiv.org/abs/2506.16406
    Generates LoRA parameters from unlabeled prompts.

12. **HyperNetworks.** David Ha, Andrew Dai, Quoc V. Le. ICLR 2017 (S2). arXiv:1609.09106. https://arxiv.org/abs/1609.09106

13. **HyperTuning: Toward Adapting Large Language Models without Back-propagation.** Jason Phang, Yi Mao, Pengcheng He, Weizhu Chen. ICML 2023 (S2). arXiv:2211.12485. https://arxiv.org/abs/2211.12485

14. **Neural Network Diffusion.** Kai Wang, Dongwen Tang, Boya Zeng, et al. arXiv 2024. arXiv:2402.13144. https://arxiv.org/abs/2402.13144
    Latent diffusion over network parameters.

15. **Towards Scalable and Versatile Weight Space Learning.** Konstantin Schürholt, Michael W. Mahoney, Damian Borth. ICML 2024. arXiv:2406.09997. https://arxiv.org/abs/2406.09997
    Learns representations of whole networks' weights for analysis and generation.

16. **Locating and Editing Factual Associations in GPT (ROME).** Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov. NeurIPS 2022. arXiv:2202.05262. https://arxiv.org/abs/2202.05262
    Closed-form rank-one weight edits found by causal tracing.

17. **Fast Model Editing at Scale (MEND).** Eric Mitchell, Charles Lin, Antoine Bosselut, Chelsea Finn, Christopher D. Manning. ICLR 2022. arXiv:2110.11309. https://arxiv.org/abs/2110.11309
    Small editor networks transform gradients into targeted weight edits.

18. **Tracr: Compiled Transformers as a Laboratory for Interpretability.** David Lindner, János Kramár, Sebastian Farquhar, Matthew Rahtz, Thomas McGrath, Vladimir Mikulik. NeurIPS 2023 (Spotlight). arXiv:2301.05062. https://arxiv.org/abs/2301.05062
    Compiles human-written programs into transformer weights. Hand-specified weights by algorithm.

## Honest assessment: closest prior work and what is left

**No single paper I found has the full combination** (read + write + gate, a non-LLM expert, both networks frozen, mid-layer splice). But every individual component has a close precedent, several of them from 2026, and two papers come near the whole.

Closest to the full combination: **The Bicameral Model** (Flamant, Ghai, Shimizu; arXiv:2605.11167). It has both models frozen, hidden-state coupling in both directions, a learned gate trained from task loss alone, about 1% trainable parameters, and a head-to-head comparison with trained text tool calling. What it lacks relative to the idea: the second network is another language model that operates the tool, not a non-language expert whose own activations are the object of interest; the interface is an MLP translation with a convex gate mix, not cross-attention; and no exact-identity guarantee is stated for a closed gate. A reviewer could reasonably describe the proposed work as "Bicameral with a non-LLM expert and cross-attention".

Closest per component, for a non-LLM game expert:

- READ: **Queen** (arXiv:2610.03695) already does gated cross-attention from an LM to a frozen Lc0 encoder with both frozen in the first stage, and **LLAMIA** (arXiv:2609.00474, EMNLP 2026) already runs the latent-versus-tool-call comparison on a frozen Lc0 and names the gap "verbalization debt". **AI Mindmeld** (arXiv:2610.30215) does frozen specialist to frozen LLM at middle layers for scientific models. The claim "an LLM reading a frozen expert's activations beats seeing only its output" is therefore not new in 2026.
- WRITE: **UniMaia** (arXiv:2605.27767) already steers a frozen Lc0 policy's strength and openings from natural language through zero-initialised residuals. de Vries et al. 2017 did language-conditioned modulation of a fixed pretrained ResNet, and Karvonen 2024 changed chess strength by adding a skill vector.
- GATE: **OccamLLM**'s switch, **GILL**'s decision module, MeCo and Probe&Prefill all compute a use-the-module decision from frozen LLM hidden states.

What appears not to have been done, as far as I could find:

1. Reading from and writing into the *same* frozen non-LLM expert through one small bridge attached to a frozen LLM. Queen and LLAMIA read only; UniMaia writes only and has no generating LLM.
2. The write signal coming from the LLM's own residual stream mid-computation, so that the same forward pass that understands "go easy on me" also modulates the expert. UniMaia uses a separate text encoder and a sizeable ControlNet branch; CHSM8 fine-tunes the chess model.
3. A content-dependent router over a non-LLM expert that gives exact identity on the LLM when closed. Flamingo and LLaMA-Adapter gates are static scalars; the Bicameral gate is a sigmoid with no exactness claim; Skydive Duo's exact no-op is a modality flag, not a learned decision.
4. Keeping the LLM frozen through the whole pipeline with a non-LLM game expert. Queen and LLAMIA both train the LM after the alignment stage.

Points a skeptical reviewer will raise:

- "Arbitrary architecture" is a weaker novelty claim than it sounds for the read path: Flamingo and Frozen read CNN-family encoders, and LiMBeR shows a linear map is enough. The CNN-policy case matters mainly for the write path.
- A sigmoid or tanh gate is never exactly zero. "Bit-identical when closed" needs a hard threshold or a straight-through gate, and that should be stated and tested.
- The Bicameral paper reports that trained text tool baselines beat latent coupling on arithmetic and that coupling hurt GSM8K. LLAMIA reports the opposite direction for chess. The tool-calling comparison has to use a trained, parameter-matched tool-calling baseline on the same frozen LLM, or it will not be believed.
- XBridge documents entity-identity loss in cross-attention bridges between models. The equivalent failure here (losing which square or which class) should be checked.
- This area moved fast between May and December 2026. Queen, LLAMIA, UniMaia, the Bicameral Model and AI Mindmeld should all be cited and, where code exists, compared against.

## UNVERIFIED (do not cite without checking)

- "Steering GPT-2-XL by adding an activation vector" (Turner et al., 2023 blog post, the precursor to arXiv:2308.10248). I verified the arXiv paper only, not the post or its exact title and author list.
- Conference versions that I believe exist but did not confirm on a page: Lenc & Vedaldi at CVPR 2015; Schut et al. (arXiv:2310.16410) in PNAS; Allie (arXiv:2410.03893) at ICLR 2025; pi_0 (arXiv:2410.24164) at RSS 2025; RouteLLM (arXiv:2406.18665) at ICLR 2025; LISA (arXiv:2308.00692) at CVPR 2024; MAIA (arXiv:2404.14394) at ICML 2024; the Science 2018 version of AlphaZero.
- Conference years for entries marked (S2): the venue name is from Semantic Scholar, the year is from my memory.
- X-InstructBLIP and ImageBind-LLM, named by AI Mindmeld as its closest prior work. Not opened.
- "Freeze-Omni", "Mixture-of-Transformers" and "LMFusion", named by Skydive Duo as closest prior work. Not opened.
- Chain-of-Tools (Wu et al., 2025), reported by a search summary as using hidden states for tool triggering. Not opened.
- Critiques of the weight-space-programming post attributed by a search summary to Sean Goedecke and Matthew Honnibal. Not opened.
- Hugging Face reproduction of the Qwen edit (51.0% on MATH-500) attributed by a search summary to Ahsen Khaliq. Not opened.
- "Inter-Model Semantic Hub: Training-Free Latent Transfer from a DNA Model into Frozen Language Models" (search hit arXiv:2611.05401) and "SAVERA" (search hit arXiv:2611.32828). Titles seen in search results only.
- "Zero-Gated Cross-Attention" (arXiv:2611.01116, Basavaraj R M, Manav Verma). The arXiv page exists and I opened it, but the abstract reports 40.4 billion trainable adapter parameters and a training loss of 0.0007 for a "technical report"; I would not cite it as evidence.
- Pika's architecture sentence (frozen LLM and protein LM with gated cross-attention), see a.20.
- The per-layer Elo figures for Leela in d.19.

## BibTeX (verified entries only)

```bibtex
% ---------- a) composition of frozen models ----------
@article{bansal2024calm,
  title={LLM Augmented LLMs: Expanding Capabilities through Composition},
  author={Bansal, Rachit and Samanta, Bidisha and Dalmia, Siddharth and Gupta, Nitish and Vashishth, Shikhar and Ganapathy, Sriram and Bapna, Abhishek and Jain, Prateek and Talukdar, Partha},
  journal={arXiv preprint arXiv:2401.02412}, year={2024}, note={ICLR 2024}
}
@article{alayrac2022flamingo,
  title={Flamingo: a Visual Language Model for Few-Shot Learning},
  author={Alayrac, Jean-Baptiste and Donahue, Jeff and Luc, Pauline and others},
  journal={arXiv preprint arXiv:2204.14198}, year={2022}, note={NeurIPS 2022}
}
@article{tsimpoukelli2021frozen,
  title={Multimodal Few-Shot Learning with Frozen Language Models},
  author={Tsimpoukelli, Maria and Menick, Jacob and Cabi, Serkan and Eslami, S. M. Ali and Vinyals, Oriol and Hill, Felix},
  journal={arXiv preprint arXiv:2106.13884}, year={2021}, note={NeurIPS 2021}
}
@article{li2023blip2,
  title={{BLIP-2}: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models},
  author={Li, Junnan and Li, Dongxu and Savarese, Silvio and Hoi, Steven},
  journal={arXiv preprint arXiv:2301.12597}, year={2023}, note={ICML 2023}
}
@article{liu2023llava,
  title={Visual Instruction Tuning},
  author={Liu, Haotian and Li, Chunyuan and Wu, Qingyang and Lee, Yong Jae},
  journal={arXiv preprint arXiv:2304.08485}, year={2023}, note={NeurIPS 2023}
}
@article{eichenberg2021magma,
  title={{MAGMA} -- Multimodal Augmentation of Generative Models through Adapter-based Finetuning},
  author={Eichenberg, Constantin and Black, Sidney and Weinbach, Samuel and Parcalabescu, Letitia and Frank, Anette},
  journal={arXiv preprint arXiv:2112.05253}, year={2021}, note={EMNLP 2022}
}
@article{zhang2023llamaadapter,
  title={{LLaMA-Adapter}: Efficient Fine-tuning of Language Models with Zero-init Attention},
  author={Zhang, Renrui and Han, Jiaming and Liu, Chris and others},
  journal={arXiv preprint arXiv:2303.16199}, year={2023}, note={ICLR 2024}
}
@article{mokady2021clipcap,
  title={{ClipCap}: {CLIP} Prefix for Image Captioning},
  author={Mokady, Ron and Hertz, Amir and Bermano, Amit H.},
  journal={arXiv preprint arXiv:2111.09734}, year={2021}
}
@article{merullo2022limber,
  title={Linearly Mapping from Image to Text Space},
  author={Merullo, Jack and Castricato, Louis and Eickhoff, Carsten and Pavlick, Ellie},
  journal={arXiv preprint arXiv:2209.15162}, year={2022}, note={ICLR 2023}
}
@article{zhu2023minigpt4,
  title={{MiniGPT-4}: Enhancing Vision-Language Understanding with Advanced Large Language Models},
  author={Zhu, Deyao and Chen, Jun and Shen, Xiaoqian and Li, Xiang and Elhoseiny, Mohamed},
  journal={arXiv preprint arXiv:2304.10592}, year={2023}, note={ICLR}
}
@article{shukor2023epalm,
  title={{eP-ALM}: Efficient Perceptual Augmentation of Language Models},
  author={Shukor, Mustafa and Dancette, Corentin and Cord, Matthieu},
  journal={arXiv preprint arXiv:2303.11403}, year={2023}, note={ICCV 2023}
}
@article{lu2021fpt,
  title={Pretrained Transformers as Universal Computation Engines},
  author={Lu, Kevin and Grover, Aditya and Abbeel, Pieter and Mordatch, Igor},
  journal={arXiv preprint arXiv:2103.05247}, year={2021}
}
@article{pang2023frozenllmlayers,
  title={Frozen Transformers in Language Models Are Effective Visual Encoder Layers},
  author={Pang, Ziqi and Xie, Ziyang and Man, Yunze and Wang, Yu-Xiong},
  journal={arXiv preprint arXiv:2310.12973}, year={2023}, note={ICLR 2024}
}
@article{koh2023gill,
  title={Generating Images with Multimodal Language Models},
  author={Koh, Jing Yu and Fried, Daniel and Salakhutdinov, Ruslan},
  journal={arXiv preprint arXiv:2305.17216}, year={2023}, note={NeurIPS 2023}
}
@article{koh2023fromage,
  title={Grounding Language Models to Images for Multimodal Inputs and Outputs},
  author={Koh, Jing Yu and Salakhutdinov, Ruslan and Fried, Daniel},
  journal={arXiv preprint arXiv:2301.13823}, year={2023}, note={ICML 2023}
}
@article{wu2023nextgpt,
  title={{NExT-GPT}: Any-to-Any Multimodal {LLM}},
  author={Wu, Shengqiong and Fei, Hao and Qu, Leigang and Ji, Wei and Chua, Tat-Seng},
  journal={arXiv preprint arXiv:2309.05519}, year={2023}, note={ICML 2024}
}
@article{lai2023lisa,
  title={{LISA}: Reasoning Segmentation via Large Language Model},
  author={Lai, Xin and Tian, Zhuotao and Chen, Yukang and Li, Yanwei and Yuan, Yuhui and Liu, Shu and Jia, Jiaya},
  journal={arXiv preprint arXiv:2308.00692}, year={2023}
}
@article{mo2025xfusion,
  title={{X-Fusion}: Introducing New Modality to Frozen Large Language Models},
  author={Mo, Sicheng and Nguyen, Thao and Huang, Xun and others},
  journal={arXiv preprint arXiv:2504.20996}, year={2025}, note={ICCV 2025}
}
@article{liu2023molca,
  title={{MolCA}: Molecular Graph-Language Modeling with Cross-Modal Projector and Uni-Modal Adapter},
  author={Liu, Zhiyuan and Li, Sihang and Luo, Yanchen and Fei, Hao and Cao, Yixin and Kawaguchi, Kenji and Wang, Xiang and Chua, Tat-Seng},
  journal={arXiv preprint arXiv:2310.12798}, year={2023}, note={EMNLP 2023}
}
@article{carrami2024pqa,
  title={{PQA}: Zero-shot Protein Question Answering for Free-form Scientific Enquiry with Large Language Models},
  author={Carrami, Eli M and Sharifzadeh, Sahand},
  journal={arXiv preprint arXiv:2402.13653}, year={2024}
}
@article{golkar2026mindmeld,
  title={{AI} Mindmeld: A Latent Interconnect Protocol},
  author={Golkar, Siavash and Kovalic, Jake and Ho, Shirley},
  journal={arXiv preprint arXiv:2610.30215}, year={2026}
}
@article{flamant2026bicameral,
  title={The Bicameral Model: Bidirectional Hidden-State Coupling Between Parallel Language Models},
  author={Flamant, Cedric and Ghai, Udaya and Shimizu, Kanna},
  journal={arXiv preprint arXiv:2605.11167}, year={2026}
}
@article{yang2026xbridge,
  title={{XBridge}: Entity-Grounded Latent Bridge for Heterogeneous {LLM} Communication},
  author={Yang, Wooseong and Huang, Wei-Chieh and Zhang, Weizhi and Wang, Yu and Yu, Philip S. and Lee, Junhyun},
  journal={arXiv preprint arXiv:2608.11676}, year={2026}, note={NeurIPS 2026}
}
@article{yu2026skydiveduo,
  title={Skydive Duo: Bridge, Don't Swallow -- Differentiable Latent Bridging for Drift-Free Multimodality and Full-Duplex Speech},
  author={Yu, Qize and Cui, Ziteng and Chen, Yue and others},
  journal={arXiv preprint arXiv:2612.27098}, year={2026}
}
@article{ramesh2025communicating,
  title={Communicating Activations Between Language Model Agents},
  author={Ramesh, Vignav and Li, Kenneth},
  journal={arXiv preprint arXiv:2501.14082}, year={2025}, note={ICML 2025}
}
@article{fu2025c2c,
  title={Cache-to-Cache: Direct Semantic Communication Between Large Language Models},
  author={Fu, Tianyu and Min, Zihan and Zhang, Hanling and Yan, Jichao and Dai, Guohao and Ouyang, Wanli and Wang, Yu},
  journal={arXiv preprint arXiv:2510.03215}, year={2025}, note={ICLR 2026}
}
@article{zou2025latentmas,
  title={Latent Collaboration in Multi-Agent Systems},
  author={Zou, Jiaru and Qiu, Ruizhong and Li, Gaotang and others},
  journal={arXiv preprint arXiv:2511.20639}, year={2025}, note={ICML 2026}
}
@article{du2025interlat,
  title={Enabling Agents to Communicate Entirely in Latent Space},
  author={Du, Zhuoyun and Wang, Runze and Bai, Huiyu and others},
  journal={arXiv preprint arXiv:2511.09149}, year={2025}, note={ACL 2026}
}
@article{masukawa2026nmusketeers,
  title={$n$-Musketeers: Reinforcement Learning Shapes Collaboration Among Language Models},
  author={Masukawa, Ryozo and Yun, Sanggeon and Oh, Hyunwoo and others},
  journal={arXiv preprint arXiv:2602.09173}, year={2026}
}
@article{armstrong2026deadweights,
  title={Dead Weights, Live Signals: Feedforward Graphs of Frozen Language Models},
  author={Armstrong, Marcus and Ayoobi, Navid and Mukherjee, Arjun},
  journal={arXiv preprint arXiv:2604.08335}, year={2026}
}
@article{yu2026tokenmem,
  title={{TokenMem}: Faithful Knowledge Injection for Frozen {LLMs}},
  author={Yu, Chengzhang and Zheng, Chenyang and Lu, Zening and He, Yingru and Huang, Yutong and Zhang, Yiming and Xu, Yue and Jin, Zhanpeng},
  journal={arXiv preprint arXiv:2607.22625}, year={2026}
}
@article{zeng2022socratic,
  title={Socratic Models: Composing Zero-Shot Multimodal Reasoning with Language},
  author={Zeng, Andy and Attarian, Maria and Ichter, Brian and others},
  journal={arXiv preprint arXiv:2204.00598}, year={2022}, note={ICLR}
}

% ---------- b) stitching and alignment ----------
@article{lenc2014equivalence,
  title={Understanding image representations by measuring their equivariance and equivalence},
  author={Lenc, Karel and Vedaldi, Andrea},
  journal={arXiv preprint arXiv:1411.5908}, year={2014}
}
@article{bansal2021stitching,
  title={Revisiting Model Stitching to Compare Neural Representations},
  author={Bansal, Yamini and Nakkiran, Preetum and Barak, Boaz},
  journal={arXiv preprint arXiv:2106.07682}, year={2021}, note={NeurIPS 2021}
}
@article{csiszarik2021similarity,
  title={Similarity and Matching of Neural Network Representations},
  author={Csisz{\'a}rik, Adri{\'a}n and K{\H{o}}r{\"o}si-Szab{\'o}, P{\'e}ter and Matszangosz, {\'A}kos K. and Papp, Gergely and Varga, D{\'a}niel},
  journal={arXiv preprint arXiv:2110.14633}, year={2021}, note={NeurIPS 2021}
}
@article{li2015convergent,
  title={Convergent Learning: Do different neural networks learn the same representations?},
  author={Li, Yixuan and Yosinski, Jason and Clune, Jeff and Lipson, Hod and Hopcroft, John},
  journal={arXiv preprint arXiv:1511.07543}, year={2015}, note={ICLR 2016}
}
@article{kornblith2019cka,
  title={Similarity of Neural Network Representations Revisited},
  author={Kornblith, Simon and Norouzi, Mohammad and Lee, Honglak and Hinton, Geoffrey},
  journal={arXiv preprint arXiv:1905.00414}, year={2019}, note={ICML 2019}
}
@article{moschella2022relative,
  title={Relative representations enable zero-shot latent space communication},
  author={Moschella, Luca and Maiorca, Valentino and Fumero, Marco and Norelli, Antonio and Locatello, Francesco and Rodol{\`a}, Emanuele},
  journal={arXiv preprint arXiv:2209.15430}, year={2022}, note={ICLR 2023}
}
@article{maiorca2023translation,
  title={Latent Space Translation via Semantic Alignment},
  author={Maiorca, Valentino and Moschella, Luca and Norelli, Antonio and Fumero, Marco and Locatello, Francesco and Rodol{\`a}, Emanuele},
  journal={arXiv preprint arXiv:2311.00664}, year={2023}, note={NeurIPS 2023}
}
@article{pan2023stitchable,
  title={Stitchable Neural Networks},
  author={Pan, Zizheng and Cai, Jianfei and Zhuang, Bohan},
  journal={arXiv preprint arXiv:2302.06586}, year={2023}, note={CVPR 2023}
}
@article{huh2024platonic,
  title={The Platonic Representation Hypothesis},
  author={Huh, Minyoung and Cheung, Brian and Wang, Tongzhou and Isola, Phillip},
  journal={arXiv preprint arXiv:2405.07987}, year={2024}, note={ICML 2024}
}
@article{jha2025vec2vec,
  title={Harnessing the Universal Geometry of Embeddings},
  author={Jha, Rishi and Zhang, Collin and Shmatikov, Vitaly and Morris, John X.},
  journal={arXiv preprint arXiv:2505.12540}, year={2025}, note={NeurIPS 2025}
}
@article{chen2025transferring,
  title={Transferring Linear Features Across Language Models With Model Stitching},
  author={Chen, Alan and Merullo, Jack and Stolfo, Alessandro and Pavlick, Ellie},
  journal={arXiv preprint arXiv:2506.06609}, year={2025}, note={NeurIPS 2025}
}
@article{mai2026stitching,
  title={Revisiting Model Stitching In the Foundation Model Era},
  author={Mai, Zheda and Zhang, Ke and Wang, Fu-En and others},
  journal={arXiv preprint arXiv:2603.12433}, year={2026}, note={CVPR 2026}
}

% ---------- c) reading activations ----------
@article{ghandeharioun2024patchscopes,
  title={Patchscopes: A Unifying Framework for Inspecting Hidden Representations of Language Models},
  author={Ghandeharioun, Asma and Caciularu, Avi and Pearce, Adam and Dixon, Lucas and Geva, Mor},
  journal={arXiv preprint arXiv:2401.06102}, year={2024}, note={ICML 2024}
}
@article{chen2024selfie,
  title={{SelfIE}: Self-Interpretation of Large Language Model Embeddings},
  author={Chen, Haozhe and Vondrick, Carl and Mao, Chengzhi},
  journal={arXiv preprint arXiv:2403.10949}, year={2024}, note={ICML 2024}
}
@article{pan2024latentqa,
  title={{LatentQA}: Teaching {LLMs} to Decode Activations Into Natural Language},
  author={Pan, Alexander and Chen, Lijie and Steinhardt, Jacob},
  journal={arXiv preprint arXiv:2412.08686}, year={2024}, note={ICLR 2026}
}
@article{karvonen2025oracles,
  title={Activation Oracles: Training and Evaluating {LLMs} as General-Purpose Activation Explainers},
  author={Karvonen, Adam and Chua, James and Dumas, Cl{\'e}ment and others},
  journal={arXiv preprint arXiv:2512.15674}, year={2025}
}
@article{belrose2023tunedlens,
  title={Eliciting Latent Predictions from Transformers with the Tuned Lens},
  author={Belrose, Nora and Ostrovsky, Igor and McKinney, Lev and Furman, Zach and Smith, Logan and Halawi, Danny and Biderman, Stella and Steinhardt, Jacob},
  journal={arXiv preprint arXiv:2303.08112}, year={2023}
}
@article{hernandez2022milan,
  title={Natural Language Descriptions of Deep Visual Features},
  author={Hernandez, Evan and Schwettmann, Sarah and Bau, David and Bagashvili, Teona and Torralba, Antonio and Andreas, Jacob},
  journal={arXiv preprint arXiv:2201.11114}, year={2022}, note={ICLR 2022}
}
@article{shaham2024maia,
  title={A Multimodal Automated Interpretability Agent},
  author={Shaham, Tamar Rott and Schwettmann, Sarah and Wang, Franklin and Rajaram, Achyuta and Hernandez, Evan and Andreas, Jacob and Torralba, Antonio},
  journal={arXiv preprint arXiv:2404.14394}, year={2024}
}
@article{mcgrath2021acquisition,
  title={Acquisition of Chess Knowledge in {AlphaZero}},
  author={McGrath, Thomas and Kapishnikov, Andrei and Toma{\v{s}}ev, Nenad and Pearce, Adam and Hassabis, Demis and Kim, Been and Paquet, Ulrich and Kramnik, Vladimir},
  journal={arXiv preprint arXiv:2111.09259}, year={2021}, note={PNAS}
}
@article{schut2023bridging,
  title={Bridging the Human-{AI} Knowledge Gap: Concept Discovery and Transfer in {AlphaZero}},
  author={Schut, Lisa and Tomasev, Nenad and McGrath, Tom and Hassabis, Demis and Paquet, Ulrich and Kim, Been},
  journal={arXiv preprint arXiv:2310.16410}, year={2023}
}
@article{kim2024conceptchess,
  title={Bridging the Gap between Expert and Language Models: Concept-guided Chess Commentary Generation and Evaluation},
  author={Kim, Jaechang and Goh, Jinmin and Hwang, Inseok and Cho, Jaewoong and Ok, Jungseul},
  journal={arXiv preprint arXiv:2410.20811}, year={2024}, note={NAACL 2025}
}
@article{bhaskar2026queen,
  title={Language Models that Play Chess and Explain Their Moves},
  author={Bhaskar, Adithya and Cheng, Jeffrey and Chen, Danqi},
  journal={arXiv preprint arXiv:2610.03695}, year={2026}
}
@article{si2026llamia,
  title={Exploring Collaboration between a language and a non-language agent},
  author={S I, Harini and Singh, Somesh and Singla, Yaman K and Shah, Rajiv Ratn and Doermann, David and Krishnamurthy, Balaji},
  journal={arXiv preprint arXiv:2609.00474}, year={2026}, note={EMNLP 2026}
}

% ---------- d) steering and language-conditioned modulation ----------
@article{turner2023actadd,
  title={Steering Language Models With Activation Engineering},
  author={Turner, Alexander Matt and Thiergart, Lisa and Leech, Gavin and Udell, David and Vazquez, Juan J. and Mini, Ulisse and MacDiarmid, Monte},
  journal={arXiv preprint arXiv:2308.10248}, year={2023}
}
@article{zou2023repe,
  title={Representation Engineering: A Top-Down Approach to {AI} Transparency},
  author={Zou, Andy and Phan, Long and Chen, Sarah and others},
  journal={arXiv preprint arXiv:2310.01405}, year={2023}
}
@article{panickssery2023caa,
  title={Steering Llama 2 via Contrastive Activation Addition},
  author={Panickssery, Nina and Gabrieli, Nick and Schulz, Julian and Tong, Meg and Hubinger, Evan and Turner, Alexander Matt},
  journal={arXiv preprint arXiv:2312.06681}, year={2023}, note={ACL}
}
@article{todd2023functionvectors,
  title={Function Vectors in Large Language Models},
  author={Todd, Eric and Li, Millicent L. and Sharma, Arnab Sen and Mueller, Aaron and Wallace, Byron C. and Bau, David},
  journal={arXiv preprint arXiv:2310.15213}, year={2023}, note={ICLR 2024}
}
@article{hendel2023taskvectors,
  title={In-Context Learning Creates Task Vectors},
  author={Hendel, Roee and Geva, Mor and Globerson, Amir},
  journal={arXiv preprint arXiv:2310.15916}, year={2023}, note={Findings of EMNLP 2023}
}
@article{li2023iti,
  title={Inference-Time Intervention: Eliciting Truthful Answers from a Language Model},
  author={Li, Kenneth and Patel, Oam and Vi{\'e}gas, Fernanda and Pfister, Hanspeter and Wattenberg, Martin},
  journal={arXiv preprint arXiv:2306.03341}, year={2023}, note={NeurIPS 2023}
}
@article{dathathri2019pplm,
  title={Plug and Play Language Models: A Simple Approach to Controlled Text Generation},
  author={Dathathri, Sumanth and Madotto, Andrea and Lan, Janice and Hung, Jane and Frank, Eric and Molino, Piero and Yosinski, Jason and Liu, Rosanne},
  journal={arXiv preprint arXiv:1912.02164}, year={2019}, note={ICLR 2020}
}
@article{perez2017film,
  title={{FiLM}: Visual Reasoning with a General Conditioning Layer},
  author={Perez, Ethan and Strub, Florian and de Vries, Harm and Dumoulin, Vincent and Courville, Aaron},
  journal={arXiv preprint arXiv:1709.07871}, year={2017}, note={AAAI 2018}
}
@article{devries2017modulating,
  title={Modulating early visual processing by language},
  author={de Vries, Harm and Strub, Florian and Mary, J{\'e}r{\'e}mie and Larochelle, Hugo and Pietquin, Olivier and Courville, Aaron},
  journal={arXiv preprint arXiv:1707.00683}, year={2017}, note={NIPS 2017}
}
@article{chaplot2017gated,
  title={Gated-Attention Architectures for Task-Oriented Language Grounding},
  author={Chaplot, Devendra Singh and Sathyendra, Kanthashree Mysore and Pasumarthi, Rama Kumar and Rajagopal, Dheeraj and Salakhutdinov, Ruslan},
  journal={arXiv preprint arXiv:1706.07230}, year={2017}, note={AAAI 2018}
}
@article{chevalier2018babyai,
  title={{BabyAI}: A Platform to Study the Sample Efficiency of Grounded Language Learning},
  author={Chevalier-Boisvert, Maxime and Bahdanau, Dzmitry and Lahlou, Salem and Willems, Lucas and Saharia, Chitwan and Nguyen, Thien Huu and Bengio, Yoshua},
  journal={arXiv preprint arXiv:1810.08272}, year={2018}, note={ICLR 2019}
}
@article{luketina2019survey,
  title={A Survey of Reinforcement Learning Informed by Natural Language},
  author={Luketina, Jelena and Nardelli, Nantas and Farquhar, Gregory and Foerster, Jakob and Andreas, Jacob and Grefenstette, Edward and Whiteson, Shimon and Rockt{\"a}schel, Tim},
  journal={arXiv preprint arXiv:1906.03926}, year={2019}, note={IJCAI 2019}
}
@article{jang2022bcz,
  title={{BC-Z}: Zero-Shot Task Generalization with Robotic Imitation Learning},
  author={Jang, Eric and Irpan, Alex and Khansari, Mohi and Kappler, Daniel and Ebert, Frederik and Lynch, Corey and Levine, Sergey and Finn, Chelsea},
  journal={arXiv preprint arXiv:2202.02005}, year={2022}, note={CoRL 2021}
}
@article{brohan2022rt1,
  title={{RT-1}: Robotics Transformer for Real-World Control at Scale},
  author={Brohan, Anthony and Brown, Noah and Carbajal, Justice and others},
  journal={arXiv preprint arXiv:2212.06817}, year={2022}, note={Robotics: Science and Systems}
}
@article{zhang2023controlnet,
  title={Adding Conditional Control to Text-to-Image Diffusion Models},
  author={Zhang, Lvmin and Rao, Anyi and Agrawala, Maneesh},
  journal={arXiv preprint arXiv:2302.05543}, year={2023}, note={ICCV 2023}
}
@article{mini2023maze,
  title={Understanding and Controlling a Maze-Solving Policy Network},
  author={Mini, Ulisse and Grietzer, Peli and Sharma, Mrinank and Meek, Austin and MacDiarmid, Monte and Turner, Alexander Matt},
  journal={arXiv preprint arXiv:2310.08043}, year={2023}
}
@article{karvonen2024chessworld,
  title={Emergent World Models and Latent Variable Estimation in Chess-Playing Language Models},
  author={Karvonen, Adam},
  journal={arXiv preprint arXiv:2403.15498}, year={2024}, note={Conference on Language Modeling (COLM) 2024}
}
@article{jenner2024lookahead,
  title={Evidence of Learned Look-Ahead in a Chess-Playing Neural Network},
  author={Jenner, Erik and Kapur, Shreyas and Georgiev, Vasil and Allen, Cameron and Emmons, Scott and Russell, Stuart},
  journal={arXiv preprint arXiv:2406.00877}, year={2024}, note={NeurIPS 2024}
}
@article{sandmann2025algorithm,
  title={The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network},
  author={Sandmann, Elias and Lapuschkin, Sebastian and Samek, Wojciech},
  journal={arXiv preprint arXiv:2508.21380}, year={2025}, note={NeurIPS 2026 (oral), per arXiv comment}
}
@article{haon2025vlasteering,
  title={Mechanistic interpretability for steering vision-language-action models},
  author={H{\"a}on, Bear and Stocking, Kaylene and Chuang, Ian and Tomlin, Claire},
  journal={arXiv preprint arXiv:2509.00328}, year={2025}, note={CoRL 2025}
}
@article{lin2026writeback,
  title={Steering Frozen Vision-Language-Action Policies via Training-Free Instruction Write-Back},
  author={Lin, Yu-Fan and Hsu, Chih-Chung and Li, Xin and Chang, Ming-Ching},
  journal={arXiv preprint arXiv:2612.14234}, year={2026}
}
@article{tcheng2026behavioral,
  title={Behavioral Steering of Vision-Language-Action Models in the Low-Parameter Regime},
  author={Tcheng, James and Zhu, Feiyu Gavin},
  journal={arXiv preprint arXiv:2611.00522}, year={2026}, note={NeurIPS 2026 RoboPAD Workshop}
}
@article{siu2026unimaia,
  title={{UniMaia}: Steering Chess Policies with Language for Human-like Play},
  author={Siu, Sherman and Istead, Lesley},
  journal={arXiv preprint arXiv:2605.27767}, year={2026}
}
@article{badanin2026chsm8,
  title={{CHSM8}: A Chess Transformer that Follows Natural-Language Style Prompts},
  author={Badanin, Ilia},
  journal={arXiv preprint arXiv:2610.25356}, year={2026}
}

% ---------- e) LLMs with game and control experts ----------
@article{ruoss2024amortized,
  title={Amortized Planning with Large-Scale Transformers: A Case Study on Chess},
  author={Ruoss, Anian and Del{\'e}tang, Gr{\'e}goire and Medapati, Sourabh and others},
  journal={arXiv preprint arXiv:2402.04494}, year={2024}, note={NeurIPS 2024. First version titled "Grandmaster-Level Chess Without Search"}
}
@article{feng2023chessgpt,
  title={{ChessGPT}: Bridging Policy Learning and Language Modeling},
  author={Feng, Xidong and Luo, Yicheng and Wang, Ziyan and others},
  journal={arXiv preprint arXiv:2306.09200}, year={2023}, note={NeurIPS 2023}
}
@article{fair2022cicero,
  title={Human-level play in the game of {Diplomacy} by combining language models with strategic reasoning},
  author={{Meta Fundamental AI Research Diplomacy Team (FAIR)} and Bakhtin, Anton and Brown, Noam and Dinan, Emily and others},
  journal={Science}, volume={378}, number={6624}, pages={1067--1074}, year={2022}, doi={10.1126/science.ade9097}
}
@article{ahn2022saycan,
  title={Do As I Can, Not As I Say: Grounding Language in Robotic Affordances},
  author={Ahn, Michael and Brohan, Anthony and Brown, Noah and others},
  journal={arXiv preprint arXiv:2204.01691}, year={2022}, note={CoRL 2022}
}
@article{brohan2023rt2,
  title={{RT-2}: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control},
  author={Brohan, Anthony and Brown, Noah and Carbajal, Justice and others},
  journal={arXiv preprint arXiv:2307.15818}, year={2023}, note={CoRL 2023}
}
@article{kim2024openvla,
  title={{OpenVLA}: An Open-Source Vision-Language-Action Model},
  author={Kim, Moo Jin and Pertsch, Karl and Karamcheti, Siddharth and others},
  journal={arXiv preprint arXiv:2406.09246}, year={2024}, note={CoRL 2024}
}
@article{driess2023palme,
  title={{PaLM-E}: An Embodied Multimodal Language Model},
  author={Driess, Danny and Xia, Fei and Sajjadi, Mehdi S. M. and others},
  journal={arXiv preprint arXiv:2303.03378}, year={2023}, note={ICML 2023}
}
@article{reed2022gato,
  title={A Generalist Agent},
  author={Reed, Scott and Zolna, Konrad and Parisotto, Emilio and others},
  journal={Transactions on Machine Learning Research}, year={2022}, note={arXiv:2205.06175}
}
@article{black2024pi0,
  title={$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control},
  author={Black, Kevin and Brown, Noah and Driess, Danny and others},
  journal={arXiv preprint arXiv:2410.24164}, year={2024}
}
@article{wang2025vlaadapter,
  title={{VLA-Adapter}: An Effective Paradigm for Tiny-Scale Vision-Language-Action Model},
  author={Wang, Yihao and Ding, Pengxiang and Li, Lingxiao and others},
  journal={arXiv preprint arXiv:2509.09372}, year={2025}
}
@article{silver2017alphazero,
  title={Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm},
  author={Silver, David and Hubert, Thomas and Schrittwieser, Julian and others},
  journal={arXiv preprint arXiv:1712.01815}, year={2017}
}
@article{mcilroy2020maia,
  title={Aligning Superhuman {AI} with Human Behavior: Chess as a Model System},
  author={McIlroy-Young, Reid and Sen, Siddhartha and Kleinberg, Jon and Anderson, Ashton},
  journal={arXiv preprint arXiv:2006.01855}, year={2020}, note={KDD 2020}
}
@article{tang2024maia2,
  title={Maia-2: A Unified Model for Human-{AI} Alignment in Chess},
  author={Tang, Zhenwei and Jiao, Difan and McIlroy-Young, Reid and Kleinberg, Jon and Sen, Siddhartha and Anderson, Ashton},
  journal={arXiv preprint arXiv:2409.20553}, year={2024}, note={NeurIPS 2024}
}
@article{zhang2024allie,
  title={Human-aligned Chess with a Bit of Search},
  author={Zhang, Yiming and Jacob, Athul Paul and Lai, Vivian and Fried, Daniel and Ippolito, Daphne},
  journal={arXiv preprint arXiv:2410.03893}, year={2024}
}
@article{hamade2024skillcompatible,
  title={Designing Skill-Compatible {AI}: Methodologies and Frameworks in Chess},
  author={Hamade, Karim and McIlroy-Young, Reid and Sen, Siddhartha and Kleinberg, Jon and Anderson, Ashton},
  journal={arXiv preprint arXiv:2405.05066}, year={2024}, note={ICLR 2024}
}
@article{chen2025strength,
  title={Strength Estimation and Human-Like Strength Adjustment in Games},
  author={Chen, Chun Jung and Shih, Chung-Chin and Wu, Ti-Rong},
  journal={arXiv preprint arXiv:2502.17109}, year={2025}, note={ICLR 2025}
}
@article{lee2022chesscommentary,
  title={Improving Chess Commentaries by Combining Language Models with Symbolic Reasoning Engines},
  author={Lee, Andrew and Wu, David and Dinan, Emily and Lewis, Mike},
  journal={arXiv preprint arXiv:2212.08195}, year={2022}
}
@article{schultz2024boardgames,
  title={Mastering Board Games by External and Internal Planning with Language Models},
  author={Schultz, John and Adamek, Jakub and Jusup, Matej and others},
  journal={arXiv preprint arXiv:2412.12119}, year={2024}
}
@article{tang2026masterdistillation,
  title={Grounded Chess Reasoning in Language Models via Master Distillation},
  author={Tang, Zhenwei and Wen, Qianfeng and Grief-Albert, Seth and Elgabra, Yahya and Yang, Blair and Dong, Honghua and Anderson, Ashton},
  journal={arXiv preprint arXiv:2603.20510}, year={2026}
}
@article{zhan2026dyad,
  title={Dyad: Extending Large Language Models with Native Typed Decision-Making},
  author={Zhan, Yundaichuan and Wang, Weishi and Liu, Wenbiao and Dahlmeier, Daniel and Qin, Chengwei and Li, Juncheng and Johansson, Fredrik D. and Yue, Zhongqi},
  journal={arXiv preprint arXiv:2609.36116}, year={2026}
}

% ---------- f) routing and gating ----------
@article{jacobs1991mixtures,
  title={Adaptive Mixtures of Local Experts},
  author={Jacobs, Robert A. and Jordan, Michael I. and Nowlan, Steven J. and Hinton, Geoffrey E.},
  journal={Neural Computation}, volume={3}, number={1}, pages={79--87}, year={1991}, doi={10.1162/neco.1991.3.1.79}
}
@article{shazeer2017moe,
  title={Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer},
  author={Shazeer, Noam and Mirhoseini, Azalia and Maziarz, Krzysztof and Davis, Andy and Le, Quoc and Hinton, Geoffrey and Dean, Jeff},
  journal={arXiv preprint arXiv:1701.06538}, year={2017}, note={ICLR 2017}
}
@article{fedus2021switch,
  title={Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity},
  author={Fedus, William and Zoph, Barret and Shazeer, Noam},
  journal={arXiv preprint arXiv:2101.03961}, year={2021}, note={JMLR}
}
@article{pfeiffer2020adapterfusion,
  title={{AdapterFusion}: Non-Destructive Task Composition for Transfer Learning},
  author={Pfeiffer, Jonas and Kamath, Aishwarya and R{\"u}ckl{\'e}, Andreas and Cho, Kyunghyun and Gurevych, Iryna},
  journal={arXiv preprint arXiv:2005.00247}, year={2020}, note={EACL 2021}
}
@article{bachlechner2020rezero,
  title={{ReZero} is All You Need: Fast Convergence at Large Depth},
  author={Bachlechner, Thomas and Majumder, Bodhisattwa Prasad and Mao, Huanru Henry and Cottrell, Garrison W. and McAuley, Julian},
  journal={arXiv preprint arXiv:2003.04887}, year={2020}, note={UAI}
}
@article{hu2021lora,
  title={{LoRA}: Low-Rank Adaptation of Large Language Models},
  author={Hu, Edward J. and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan and Li, Yuanzhi and Wang, Shean and Wang, Lu and Chen, Weizhu},
  journal={arXiv preprint arXiv:2106.09685}, year={2021}, note={ICLR}
}
@article{schick2023toolformer,
  title={Toolformer: Language Models Can Teach Themselves to Use Tools},
  author={Schick, Timo and Dwivedi-Yu, Jane and Dess{\`i}, Roberto and Raileanu, Roberta and Lomeli, Maria and Zettlemoyer, Luke and Cancedda, Nicola and Scialom, Thomas},
  journal={arXiv preprint arXiv:2302.04761}, year={2023}, note={NeurIPS 2023}
}
@article{hao2023toolkengpt,
  title={{ToolkenGPT}: Augmenting Frozen Language Models with Massive Tools via Tool Embeddings},
  author={Hao, Shibo and Liu, Tianyang and Wang, Zhen and Hu, Zhiting},
  journal={arXiv preprint arXiv:2305.11554}, year={2023}, note={NeurIPS 2023}
}
@article{asai2023selfrag,
  title={{Self-RAG}: Learning to Retrieve, Generate, and Critique through Self-Reflection},
  author={Asai, Akari and Wu, Zeqiu and Wang, Yizhong and Sil, Avirup and Hajishirzi, Hannaneh},
  journal={arXiv preprint arXiv:2310.11511}, year={2023}, note={ICLR}
}
@article{jiang2023flare,
  title={Active Retrieval Augmented Generation},
  author={Jiang, Zhengbao and Xu, Frank F. and Gao, Luyu and others},
  journal={arXiv preprint arXiv:2305.06983}, year={2023}, note={EMNLP 2023}
}
@article{jeong2024adaptiverag,
  title={{Adaptive-RAG}: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity},
  author={Jeong, Soyeong and Baek, Jinheon and Cho, Sukmin and Hwang, Sung Ju and Park, Jong C.},
  journal={arXiv preprint arXiv:2403.14403}, year={2024}, note={NAACL 2024}
}
@article{li2025meco,
  title={Adaptive Tool Use in Large Language Models with Meta-Cognition Trigger},
  author={Li, Wenjun and Li, Dexun and Dong, Kuicai and others},
  journal={arXiv preprint arXiv:2502.12961}, year={2025}, note={ACL 2025}
}
@article{sun2026when2tool,
  title={{LLM} Agents Already Know When to Call Tools -- Even Without Reasoning},
  author={Sun, Chung-En and Liu, Linbo and Yan, Ge and Wang, Zimo and Weng, Tsui-Wei},
  journal={arXiv preprint arXiv:2605.09252}, year={2026}, note={NeurIPS 2026}
}
@article{ong2024routellm,
  title={{RouteLLM}: Learning to Route {LLMs} with Preference Data},
  author={Ong, Isaac and Almahairi, Amjad and Wu, Vincent and Chiang, Wei-Lin and Wu, Tianhao and Gonzalez, Joseph E. and Kadous, M Waleed and Stoica, Ion},
  journal={arXiv preprint arXiv:2406.18665}, year={2024}
}
@article{chen2023frugalgpt,
  title={{FrugalGPT}: How to Use Large Language Models While Reducing Cost and Improving Performance},
  author={Chen, Lingjiao and Zaharia, Matei and Zou, James},
  journal={arXiv preprint arXiv:2305.05176}, year={2023}, note={TMLR}
}
@article{dugan2024occamllm,
  title={{OccamLLM}: Fast and Exact Language Model Arithmetic in a Single Step},
  author={Dugan, Owen and Beneto, Donato Manuel Jimenez and Loh, Charlotte and Chen, Zhuo and Dangovski, Rumen and Solja{\v{c}}i{\'c}, Marin},
  journal={arXiv preprint arXiv:2406.06576}, year={2024}, note={NeurIPS 2024}
}
@article{zhu2026colt,
  title={{CoLT}: Reasoning with Chain of Latent Tool Calls},
  author={Zhu, Fangwei and Sui, Zhifang},
  journal={arXiv preprint arXiv:2602.04246}, year={2026}
}

% ---------- g) editing or generating weights ----------
@misc{takehi2026weightspace,
  title={Sparks of Weight-Space Programming: {LLMs} can natively read \& write neural network weights},
  author={Takehi, Rikiya and Teoh, Jayden and Zhang, Alex and Khattab, Omar},
  year={2026}, month=nov,
  howpublished={\url{https://rikiyat.github.io/blog/weight-space-programming/}},
  note={Blog post, MIT CSAIL}
}
@article{cochran2026preregistered,
  title={How Much of a Weight-Space Edit's Gain Does an Inference Configuration Recover? A Preregistered Check on {Qwen3.5-0.8B}},
  author={Cochran, Theodore O.},
  journal={arXiv preprint arXiv:2612.05890}, year={2026}
}
@article{syed2026bias,
  title={A Bias in Disguise: Tiny Gradient Edits Stop a Small Language Model's Thinking Loops and Complement a Frontier Model's Weight Edit},
  author={Syed, Hussamuddin},
  journal={arXiv preprint arXiv:2611.33133}, year={2026}
}
@article{srivastava2026extinguishing,
  title={Extinguishing the Sparks of Weight-Space Programming: What Frontier {LLMs} Actually Do When They Read and Edit Neural Network Weights},
  author={Srivastava, Laven and Nandwani, Harsh},
  journal={arXiv preprint arXiv:2612.07194}, year={2026}
}
@article{hu2026exploringwsp,
  title={Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations},
  author={Hu, Junru and Tang, Cheng and Li, Wei and Zhu, Hongze and Feng, Chun-Mei and Zhang, Qi and Chen, Yirong and Hu, Ming},
  journal={arXiv preprint arXiv:2611.09382}, year={2026}
}
@article{zhang2026debugrobots,
  title={Can {LLMs} Debug Robots by Editing Their Weights?},
  author={Zhang, Jusheng and Wang, Keze and Lin, Liang},
  journal={arXiv preprint arXiv:2611.09376}, year={2026}
}
@article{marasini2026weightbench,
  title={{WeightBench}: Evaluating Language Models as Weight-Space Programmers},
  author={Marasini, Aayush and Khadka, Barsat and Rahimi, Nick},
  journal={arXiv preprint arXiv:2611.18553}, year={2026}
}
@article{goworek2026replicating,
  title={Replicating and Extending Weight-Space Programming: Frontier {LLMs} Compile Programs into Weights and Read Input Layers},
  author={Goworek, Roksana and Hickey, Alexander and Nanni, Federico and O'Reilly, Martin},
  journal={arXiv preprint arXiv:2611.21449}, year={2026}
}
@article{ahmed2026memorization,
  title={Can an {LLM} Actually Reason and Program about Neural Network's Weights or is it just memorization on steroids? Exploring "Weight-Space Programming"},
  author={Ahmed, Nazmus Sakib},
  journal={arXiv preprint arXiv:2611.08070}, year={2026}
}
@article{zweiger2025seal,
  title={Self-Adapting Language Models},
  author={Zweiger, Adam and Pari, Jyothish and Guo, Han and Aky{\"u}rek, Ekin and Kim, Yoon and Agrawal, Pulkit},
  journal={arXiv preprint arXiv:2506.10943}, year={2025}, note={NeurIPS 2025}
}
@article{charakorn2025t2l,
  title={Text-to-{LoRA}: Instant Transformer Adaption},
  author={Charakorn, Rujikorn and Cetin, Edoardo and Tang, Yujin and Lange, Robert Tjarko},
  journal={arXiv preprint arXiv:2506.06105}, year={2025}, note={ICML 2025}
}
@article{liang2025dnd,
  title={Drag-and-Drop {LLMs}: Zero-Shot Prompt-to-Weights},
  author={Liang, Zhiyuan and Tang, Dongwen and Zhou, Yuhao and others},
  journal={arXiv preprint arXiv:2506.16406}, year={2025}, note={NeurIPS 2025}
}
@article{ha2016hypernetworks,
  title={{HyperNetworks}},
  author={Ha, David and Dai, Andrew and Le, Quoc V.},
  journal={arXiv preprint arXiv:1609.09106}, year={2016}, note={ICLR 2017}
}
@article{phang2022hypertuning,
  title={{HyperTuning}: Toward Adapting Large Language Models without Back-propagation},
  author={Phang, Jason and Mao, Yi and He, Pengcheng and Chen, Weizhu},
  journal={arXiv preprint arXiv:2211.12485}, year={2022}, note={ICML}
}
@article{wang2024pdiff,
  title={Neural Network Diffusion},
  author={Wang, Kai and Tang, Dongwen and Zeng, Boya and others},
  journal={arXiv preprint arXiv:2402.13144}, year={2024}
}
@article{schurholt2024sane,
  title={Towards Scalable and Versatile Weight Space Learning},
  author={Sch{\"u}rholt, Konstantin and Mahoney, Michael W. and Borth, Damian},
  journal={arXiv preprint arXiv:2406.09997}, year={2024}, note={ICML 2024}
}
@article{meng2022rome,
  title={Locating and Editing Factual Associations in {GPT}},
  author={Meng, Kevin and Bau, David and Andonian, Alex and Belinkov, Yonatan},
  journal={arXiv preprint arXiv:2202.05262}, year={2022}, note={NeurIPS 2022}
}
@article{mitchell2021mend,
  title={Fast Model Editing at Scale},
  author={Mitchell, Eric and Lin, Charles and Bosselut, Antoine and Finn, Chelsea and Manning, Christopher D.},
  journal={arXiv preprint arXiv:2110.11309}, year={2021}, note={ICLR 2022}
}
@article{lindner2023tracr,
  title={Tracr: Compiled Transformers as a Laboratory for Interpretability},
  author={Lindner, David and Kram{\'a}r, J{\'a}nos and Farquhar, Sebastian and Rahtz, Matthew and McGrath, Thomas and Mikulik, Vladimir},
  journal={arXiv preprint arXiv:2301.05062}, year={2023}, note={NeurIPS 2023}
}
```
