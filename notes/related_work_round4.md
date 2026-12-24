# Related work, round 4: literature check for five claims

Compiled 2026-12-24 (UTC). Web search and page fetches only; nothing below is cited from memory unless it says so.

## How entries were verified

Each entry carries a tag saying what I opened in this session:

- **[A]** the arXiv abstract page `https://arxiv.org/abs/<id>`: title, authors, date, Comments field, abstract.
- **[F]** the arXiv HTML full text as well (the fetch tool reads about the first 100,000 characters, so appendices were usually not read).
- **[O]** another page: publisher, proceedings, Crossref record, blog or repository. The URL is given.

Venue is what the arXiv Comments field says. "arXiv (no venue on page)" means the page lists none, even where I believe a conference version exists. Pages were read through a summarising fetch tool, so numbers quoted here should be rechecked against the PDF before they go into the paper. Everything I could not open is in the UNVERIFIED section at the end and is not used in the assessments.

Search coverage was a few dozen queries, not a systematic review. "I found no paper that does X" means exactly that.

---

## Topic 1. Steering the strength or style of a frozen chess network

Claim under consideration: *a small write inside a frozen Maia-1900 network makes it imitate players of another rating band; evaluated on rating-labelled human games.*

**Short answer.** I found no paper that takes a frozen single-band Maia-1 network and retargets it to another rating band with a small activation-level write, scored by move matching on rating-labelled human games. Three papers come close from different sides: UniMaia (1.1), "Playing Dumb" (1.2) and Karvonen's skill vector (1.3). The general statement "a small intervention in a frozen chess network changes its skill behaviour" is published.

### Closest work

**1.1 Siu, Istead. "UniMaia: Steering Chess Policies with Language for Human-like Play."** arXiv 2026 (no venue on page). arXiv:2605.27767 **[A][F]**
A pretrained Lc0 policy network (BT4 weights) stays frozen, and a LoRA-adapted text encoder (ChessGPT-base) plus a ControlNet-style conditioning branch with a cloned policy embedder and head are trained so that prompts set opening choice and player strength. It is evaluated on rated Lichess and over-the-board games against Maia-1, Maia-2 (blitz) and Allie-Policy, and reports results competitive with those metadata-conditioned models.
Difference: the frozen base is a strong Lc0 net rather than a single-band Maia, and the conditioning is a gradient-trained side branch with its own policy head, not a small write at one layer of the frozen network; but it already shows a frozen chess policy retargeted across ratings and scored on rated human games.

**1.2 Jiao, Eilender, Tang, Anderson. "Playing Dumb: How a Chess Transformer Simulates Users Across Skill Levels."** arXiv, November 2026 (no venue on page). arXiv:2611.03439 **[A][F]**; code at https://github.com/CSSLab/maia2-skill-adaptation **[O]**
With Maia-2's backbone frozen, fine-tuning only the final linear policy head (stated as 8.2% of parameters) raises best-move accuracy in the lowest skill band from 14.4% to 82.8% on positions where skill conditioning flips a blunder into the best move, and amplifying sparse-autoencoder features at one transformer block raises it to 42.7% (random features: 16.3%). Linear probes for 172 concepts are nearly unchanged across skill conditions, so the authors conclude that skill conditioning changes how knowledge is used, not what is encoded.
Difference: the target is the engine-best move rather than human moves of another band, the network is rating-conditioned Maia-2 rather than single-band Maia-1, the head is trained by cross-entropy, and scoring uses engine metrics on a filtered position set rather than move matching on rating-labelled games.

**1.3 Karvonen. "Emergent World Models and Latent Variable Estimation in Chess-Playing Language Models."** Conference on Language Modeling 2024 (per arXiv Comments). arXiv:2403.15498 **[A]**; blog post "Manipulating Chess-GPT's World Model", 20 March 2024, https://adamkarvonen.github.io/machine_learning/2024/03/20/chess-gpt-interventions.html **[O]**
A character-level GPT trained on game transcripts linearly encodes board state and player Elo; subtracting the low-skill probe direction from the high-skill one and adding the result to the residual stream changes play. The abstract reports up to a 2.6-fold win-rate gain; the blog reports, for the 50M model against Stockfish 16 level 0, 69.6% wins unmodified, 72.3% with the positive vector and 11.9% with the negative one.
Difference: one additive direction in a text-trained transformer, measured by win rate against a weak engine; it is not a write into a Maia or Lc0 network and is not scored against human moves at a named rating.

**1.4 Sandmann, Lapuschkin, Samek. "The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network."** NeurIPS 2026 (oral), per arXiv Comments. arXiv:2508.21380 **[A]**
A logit lens on the Lc0 policy network shows that correct puzzle solutions appear in intermediate layers and are overridden by late layers that prefer safe play. Steering against those safety preferences recovers 71.7% of the "forgotten" puzzles.
Difference: this is activation steering of a frozen Lc0 network, but toward solving puzzles, not toward imitating humans of a rating band.

### Human-move models and how they get their skill conditioning

**1.5 McIlroy-Young, Sen, Kleinberg, Anderson. "Aligning Superhuman AI with Human Behavior: Chess as a Model System."** KDD 2020. arXiv:2006.01855 **[A]**; authors' blog https://csslab.cs.toronto.edu/blog/2020/08/24/maia_chess_kdd/ **[O]**
Nine AlphaZero-style networks are trained on Lichess games, one per 100-point band from 1100 to 1900, and each predicts human moves at its own band better than engines do. The blog states that the lowest cross-band accuracy (the 1900 network on 1100-rated moves) is 46% and the highest is "over 52%".
Difference: every band needs its own fully trained network; nothing is written into a frozen one. It fixes the evaluation, the floor (unmodified Maia-1900 on the target band) and the ceiling (the natively trained band network), and those blog numbers put the gap between them at a few points.

**1.6 Tang, Jiao, McIlroy-Young, Kleinberg, Sen, Anderson. "Maia-2: A Unified Model for Human-AI Alignment in Chess."** NeurIPS 2024. arXiv:2409.20553 **[A]**
One network covers all skill levels through a skill-aware attention mechanism that fuses rating embeddings with the encoded position. The abstract claims better and more coherent alignment across skill levels than separate per-band models.
Difference: rating conditioning is trained into the whole network end to end; it is the baseline a referee will ask for, not a post hoc write into a frozen single-band model.

**1.7 Monroe, Eilender, Chalmers, Tang, Anderson. "Chessformer: A Unified Architecture for Chess Modeling."** ICLR 2026. arXiv:2605.19091 **[A]**
An encoder-only transformer with one token per square and a geometric attention bias yields the Maia-3 family, at 57.1% human move matching, and a 100-Elo gain when used inside Lc0.
Difference: a newly trained, rating-conditioned model and the current accuracy ceiling; no intervention on a frozen network.

**1.8 Johnson. "ChessMimic: Per-Rating Transformer Models for Human Move, Clock, and Outcome Prediction in Online Blitz Chess."** arXiv, June 2026 (no venue on page). arXiv:2606.04473 **[A]**
Small encoder-only transformers are trained separately for each 100-Elo band and beat Maia-2 in every band on a held-out month of Lichess blitz. Clock and outcome heads are added.
Difference: again one trained model per band, the opposite of reusing one frozen model.

**1.9 McIlroy-Young, Wang, Sen, Kleinberg, Anderson. "Learning Models of Individual Behavior in Chess."** KDD 2022. arXiv:2008.10086 **[A]**
Maia is fine-tuned to individual players, which improves prediction of that player's moves and supports stylometry.
Difference: gradient fine-tuning of the network's weights, per individual, not a small write into frozen weights per band.

**1.10 Tang, Jiao, Xue, McIlroy-Young, Kleinberg, Sen, Anderson. "Learning to Imitate with Less: Efficient Individual Behavior Modeling in Chess" (Maia4All).** arXiv, July 2025 (no venue on page). arXiv:2507.21488 **[A]**
A prototype-enriched model and a prototype-matched initialisation of player embeddings let individual play be modelled from 20 games instead of 5,000.
Difference: the adapted object is small (an embedding), but it is an input the network was trained to accept and it is fitted by gradient descent, per player.

**1.11 Omi, Caccia, Sarkar, Ash, Sen. "Generative Modeling of Individual Behavior at Scale."** arXiv, February 2025 (no venue on page). arXiv:2502.14998 **[A]**
Parameter-efficient fine-tuning learns a style vector per player (47,864 chess players) that mixes shared adapter "skills". The style-vector space can be steered toward a desired property.
Difference: steering happens in a learned style-vector space over trained adapters, not by an activation write in a frozen network, and the unit is the individual, not the rating band.

**1.12 Sogliuzzo, Rautureau, Piette. "Toward Modeling Player-Specific Chess Behaviors."** arXiv, May 2026 (no venue on page). arXiv:2605.11893 **[A]**
Champion-specific embeddings are trained for Maia-2 and combined with a limited MCTS, evaluated on 16 world champions with a Jensen-Shannon style metric.
Difference: trained embeddings plus search on a conditioned model.

**1.13 Zhang, Jacob, Lai, Fried, Ippolito. "Human-aligned Chess with a Bit of Search" (Allie).** arXiv, October 2024 (no venue on page). arXiv:2410.03893 **[A]**
A model trained on human game logs predicts moves, pondering time and resignation, and a time-adaptive MCTS keeps the skill gap to about 49 Elo against 1000 to 2600 rated opponents.
Difference: strength is matched by training and search, not by intervening on a frozen network.

**1.14 Jacob, Wu, Farina, Lerer, Hu, Bakhtin, Andreas, Brown. "Modeling Strong and Human-Like Gameplay with KL-Regularized Search."** arXiv, December 2021 (no venue on page). arXiv:2112.07544 **[A]**
Search regularised toward an imitation-learned policy improves both human-move prediction and strength in chess and Go.
Difference: a search-time mechanism around a frozen policy; no write inside the network.

**1.15 Hamade, McIlroy-Young, Sen, Kleinberg, Anderson. "Designing Skill-Compatible AI: Methodologies and Frameworks in Chess."** ICLR 2024. arXiv:2405.05066 **[A]**
Collaborative chess variants measure how well a strong agent works with weaker partners, and three methods produce agents that beat an AlphaZero-style engine as partners while being weaker at standard chess.
Difference: new agents are trained for compatibility; nothing is steered post hoc.

**1.16 Zhang, Zhu, Saphra, Kleiman, Edelman, Tambe, Kakade, Malach. "Transcendence: Generative Models Can Outperform The Experts That Train Them."** arXiv, June 2024 (no venue on page). arXiv:2406.11741 **[A]**
A transformer trained on chess transcripts sometimes plays better than any player in its data, and the paper proves and tests that low-temperature sampling enables this.
Difference: strength moves through sampling temperature, with no activation change; temperature on Maia-1900's logits is a zero-parameter baseline the claim should be compared with.

**1.17 Rigaki, Garcia. "Out of Book: Predicting Human Chess Moves When Opening Theory Disappears."** arXiv, December 2026, under review. arXiv:2612.07598 **[A]**
Maia-3 predicts human moves much worse in Chess960 (perplexity 1.6 to 1.9 times higher), and larger models transfer worse zero-shot but adapt better.
Difference: a generalisation study of trained models. A search snippet says it lists parameter-efficient adaptation of rating embeddings or last layers as future work; I did not confirm that sentence on the page.

### Interpretability and interventions on chess networks

**1.18 McGrath, Kapishnikov, Tomašev, Pearce, Hassabis, Kim, Paquet, Kramnik. "Acquisition of Chess Knowledge in AlphaZero."** arXiv:2111.09259 **[A]** (the page gives DOI 10.1073/pnas.2206625119, i.e. PNAS, without naming the venue)
Probes for many human chess concepts show when and where they appear in AlphaZero during training.
Difference: reads concepts; does not change behaviour.

**1.19 Schut, Tomašev, McGrath, Hassabis, Paquet, Kim. "Bridging the Human-AI Knowledge Gap: Concept Discovery and Transfer in AlphaZero."** arXiv, October 2023 (no venue on page). arXiv:2310.16410 **[A]**
New concepts are extracted from AlphaZero and taught to four grandmasters, who improve on prototype positions.
Difference: transfers concepts to people, not a skill change in the network.

**1.20 Jenner, Kapur, Georgiev, Allen, Emmons, Russell. "Evidence of Learned Look-Ahead in a Chess-Playing Neural Network."** NeurIPS 2024. arXiv:2406.00877 **[A]**; proceedings page https://proceedings.neurips.cc/paper_files/paper/2024/hash/37d9f19150fce07bced2a81fc87d47a6-Abstract-Conference.html **[O]**
Activation patching, attention analysis and a probe (92% accuracy for the move two plies ahead) show that the Lc0 policy network represents future moves.
Difference: causal analysis of a frozen network, not control of its strength.

**1.21 Cruz. "Understanding the learned look-ahead behavior of chess neural networks."** arXiv, May 2025 (no venue on page). arXiv:2505.21552 **[A]**
Extends Jenner et al.: look-ahead in Lc0 depends on the position and reaches up to seven moves.
Difference: analysis only.

**1.22 Poupart. "Contrastive Sparse Autoencoders for Interpreting Planning of Chess-Playing Agents."** Workshop on Interpretable Policies in RL at RLC 2024. arXiv:2406.04028 **[A]**
Sparse autoencoders trained on pairs of trajectories extract plan-related features from a chess agent. The abstract mentions no steering.
Difference: feature discovery without intervention on play.

**1.23 Davis, Vasquez Ferrer, Sukthankar. "Exploring the Limits of Probes for Latent Representation Edits in GPT Models."** AI (MDPI) 7(3):92, 2026. https://www.mdpi.com/2673-2688/7/3/92 **[O]**
In a 12-layer GPT-2 trained on chess moves, hidden-state edits built from linear probes keep outputs legal about 88% of the time against about 41% for edits built from SAE latents.
Difference: edits the board representation of a text-trained model, not skill, and not a Maia or Lc0 network.

**1.24 Litman. "Increasing Skill Level Recruits Deeper Attention Layers in a Frozen Chess Transformer."** arXiv, September 2026 (no venue on page). arXiv:2609.23917 **[A]**
With Maia-3 frozen and only the Elo input varied from 700 to 2500, ablating every attention head shows that higher skill moves the causal centre of the computation deeper.
Difference: skill is varied through an input the model was trained on; the interventions are ablations for analysis.

**1.25 Lomasov, Goldfeder, Erol, So, Yan, Howard, Kutz, Shwartz-Ziv. "Exploring Human-AI Conceptual Alignment through the Prism of Chess."** arXiv, October 2025 (no venue on page). arXiv:2510.26025 **[A]**
In a 270M chess transformer, early layers encode human concepts at up to 85% probe accuracy and deeper layers at 50 to 65%; Chess960 lowers concept recognition by 10 to 20%.
Difference: probing only.

**1.26 Marsella, Vlaar, Deligianni. "Concept Decodability Across Chess Architectures: Testing Whether Human-Aligned Models Encode Concepts More Linearly."** Poster, WiML affinity event at NeurIPS 2026. https://neurips.cc/virtual/2026/179397 **[O]**
Linear probes for 81 concepts on a pre-output layer find Maia-2 most decodable, Allie least and Stockfish NNUE in between.
Difference: probing only.

---

## Topic 2. Natural-language control of an expert network from a frozen language model, without fine-tuning either

**Short answer.** Language control of a frozen chess policy's strength is published (UniMaia, 1.1), with a trained text encoder rather than a generating LLM. In robotics, a frozen vision-language model steering a frozen policy with no training at all is published (2.5, 2.6). I found no paper in which a frozen generating LLM's own hidden state steers a frozen game network with neither model fine-tuned.

**2.1 UniMaia** (see 1.1). arXiv:2605.27767 **[A][F]**
Prompts such as a stated rating or opening steer a frozen Lc0 policy through a trained text encoder and conditioning branch. The only generative LLM in the paper (GPT-3.5 Turbo Instruct) is a baseline.
Difference: the language side is a LoRA-tuned encoder trained for this purpose, so "without fine-tuning either" does not hold, and no LLM reads the expert or answers in text.

**2.2 Badanin. "CHSM8: A Chess Transformer that Follows Natural-Language Style Prompts."** arXiv, October 2026 (no venue on page). arXiv:2610.25356 **[A]**
A 210M-parameter chess transformer trained on about 1.07B Lichess games is given a frozen text encoder through gated cross-attention by supervised fine-tuning and then DPO on mismatched style descriptions. It reaches 1837 Elo against strength-limited Stockfish, and style adherence rises on every prompt tested.
Difference: the chess model itself is trained and fine-tuned for language conditioning; only the text encoder is frozen.

**2.3 Bhaskar, Cheng, Chen. "Language Models that Play Chess and Explain Their Moves" (Queen).** arXiv, October 2026 (no venue on page). arXiv:2610.03695 **[A][F]**
A Lc0 BT5 encoder is connected to SmolLM3-3B by cross-attention; in the first stage both are frozen and only the bridge is trained, then the LM is fine-tuned through iterative distillation, taking play from 1724 to 2514 Elo. The paper reports no language control of strength or style.
Difference: reads the expert only, never writes into it, and fine-tunes the LM after the alignment stage.

**2.4 Harini S I, Singh, Singla, Shah, Doermann, Krishnamurthy. "Exploring Collaboration between a language and a non-language agent" (LLAMIA).** EMNLP 2026. arXiv:2609.00474 **[A][F]**
A frozen Lc0 BT4 network's states are projected into the LLM's token stream as learned state tokens; stage 1 keeps the LLM frozen and stage 2 trains the LLM and bridge jointly by reinforcement learning, with the tool call as an action the policy learns to take or skip. The 14B model matches or beats specialists and GPT-5.1 with tools on six chess tasks.
Difference: the LLM is trained in stage 2 and nothing is written into the chess network.

**2.5 Liu, Singh, Xu, Duan, Krishna. "VLS: Steering Pretrained Robot Policies via Vision-Language Models."** arXiv, February 2026 (no venue on page). arXiv:2602.03973 **[A]**
A vision-language model writes reward functions at inference time that guide the sampling of a frozen diffusion or flow-matching robot policy. Nothing is trained.
Difference: both models are frozen and language steers the policy, but through generated reward code and guided sampling, not through hidden states, and not in a game with skill labels.

**2.6 Lin, Hsu, Li, Chang. "Steering Frozen Vision-Language-Action Policies via Training-Free Instruction Write-Back."** arXiv, December 2026 (no venue on page). arXiv:2612.14234 **[A]**
The difference between the model's encoding of the instruction and of a neutral prompt is written back into the image keys and values that the action expert attends to, with no trained parameters. Named-mug picks rise from 50.8% to 94.2% and LIBERO-CF success from 11.4% to 22.8%, at a cost of 4.05 points on LIBERO.
Difference: an activation-level, training-free language write into a frozen policy, but inside one vision-language-action model whose language and action parts were trained together.

**2.7 Flamant, Ghai, Shimizu. "The Bicameral Model: Bidirectional Hidden-State Coupling Between Parallel Language Models."** arXiv, May 2026, v2 December 2026 (no venue on page). arXiv:2605.11167 **[A][F]**
Two frozen language models exchange hidden states through a trained translation network and gate (about 1% of parameters), the auxiliary model operating a calculator, solver or sandbox. Arithmetic accuracy rises from 38% to 96%.
Difference: both ends are language models and the interface is trained by backpropagation through both.

**2.8 Golkar, Kovalic, Ho. "AI Mindmeld: A Latent Interconnect Protocol."** arXiv, October 2026 (no venue on page). arXiv:2610.30215 **[A]**
With LLMs and protein and molecule specialists all frozen, trained connectors map specialist representations into LLM internal states, and independently trained connectors compose. Results improve with LLM capability.
Difference: read direction only, for scientific encoders; the LLM does not control the specialist.

**2.9 Feng, Luo, Wang, Tang, Yang, Shao, Mguni, Du, Wang. "ChessGPT: Bridging Policy Learning and Language Modeling."** NeurIPS 2023. arXiv:2306.09200 **[A]**
A GPT-style model is trained on a large dataset of games paired with language to combine policy learning and language modelling.
Difference: one model trained on both; no frozen components.

**2.10 Zhang, Han, Li, Chen, Lin. "Complete Chess Games Enable LLM Become A Chess Master" (ChessLLM).** NAACL 2025. arXiv:2501.17186 **[A]**
An LLM is fine-tuned on complete games and reaches 1788 Elo against Stockfish with up to 10 samples.
Difference: the LLM is fine-tuned to be the player; there is no separate expert.

**2.11 Kim, Goh, Hwang, Cho, Ok. "Bridging the Gap between Expert and Language Models: Concept-guided Chess Commentary Generation and Evaluation."** NAACL 2025. arXiv:2410.20811 **[A]**
Concept explanations extracted from an expert chess model guide an LLM's commentary, with a GPT-based evaluation.
Difference: the expert's information reaches the LLM as text and concepts, and the LLM does not steer the expert.

**2.12 Cui, Ling, Ng. "Communicating Chess Strategies in Natural Language."** arXiv, July 2026 (no venue on page). arXiv:2607.11486 **[A]**
A pipeline verbalises engine strategies and an evaluation tests whether the descriptions help human and LLM players.
Difference: language goes from engine to player; it does not control a network.

**2.13 Meta Fundamental AI Research Diplomacy Team (FAIR), Bakhtin, Brown, et al. "Human-level play in the game of Diplomacy by combining language models with strategic reasoning" (Cicero).** Science 378(6624):1067-1074, 9 December 2022. Crossref record https://api.crossref.org/works/10.1126/science.ade9097 **[O]** (metadata only; science.org and PubMed were not readable)
A dialogue model is combined with a planning engine in Diplomacy.
Difference: the language model was fine-tuned on game dialogue, and coupling is through intents, not activations.

**Language-driven difficulty adjustment.** I opened no paper on this. A search returned only items I could not verify (see UNVERIFIED), none of which appeared to steer a trained game network; they adjust game parameters or generate rules.

---

## Topic 3. Interfaces in which every fitted part is convex or closed form

Claim under consideration: *all fitted components of the interface are convex problems with global optima; no gradient step passes through either network.*

**Short answer.** Each ingredient is published. A closed-form map from a frozen non-language model into a frozen LLM's middle layers, with no gradient through either, appeared in October 2026 (3.1). Logistic-regression routers on frozen hidden states are common (3.9 to 3.11). I found no paper in which router, read path and write path into a non-language expert are all fitted this way and that states the property as a design constraint.

**3.1 Fatehi. "Inter-Model Semantic Hub: Training-Free Latent Transfer from a DNA Model into Frozen Language Models."** arXiv, October 2026, v2 December 2026 (no venue on page). arXiv:2611.05401 **[A][F]**
A frozen DNA model's (Evo 2) gene representation is mapped by an affine ridge regression, "closed form, in float64, and deterministic", onto the host LLM's representation of the gene's name, and written into hidden states after an early block (for example block 6 of 32); "no gradient passes through the host". On four LLMs, accuracy on five-option questions about held-out genes rises from 20% to 37 to 46%, comparable to a trained MLP adaptor without its failed seeds.
Difference: read direction only, one ridge map, no router and no write into the expert; the paper does not use the word convex. It is the paper that most directly limits a "first gradient-free interface between a non-text model and a frozen LLM" claim. Its related work lists further closed-form maps between LLMs that I did not open (see UNVERIFIED).

**3.2 Maiorca, Moschella, Norelli, Fumero, Locatello, Rodolà. "Latent Space Translation via Semantic Alignment."** NeurIPS 2023. arXiv:2311.00664 **[A]**
Representations of different pretrained networks are translated into each other with transformations estimated by standard algebraic procedures that have closed-form solutions. Encoders and decoders are stitched without further training, across modalities.
Difference: stitching between encoders and classifier heads, not an LLM with a game network, and no router.

**3.3 Moschella, Maiorca, Fumero, Norelli, Locatello, Rodolà. "Relative representations enable zero-shot latent space communication."** ICLR 2023. arXiv:2209.15430 **[A]**
Each sample is represented by its similarities to a fixed set of anchors, which makes latent spaces comparable across training runs with no extra training. This enables zero-shot stitching.
Difference: needs modules trained on the relative representation; it does not fit an interface between two fixed networks.

**3.4 Csiszárik, Kőrösi-Szabó, Matszangosz, Papp, Varga. "Similarity and Matching of Neural Network Representations."** NeurIPS 2021. arXiv:2110.14633 **[A]**
Two trained networks are joined by an affine stitching layer, and several classes of linear maps are compared. A search snippet of the supplement says the layer is initialised at the least-squares solution before task-loss training; I did not confirm that on a page I opened.
Difference: same-architecture vision networks, and least squares is used as an initialisation, not as the whole procedure.

**3.5 Balogh, Jelasity. "How not to Stitch Representations to Measure Similarity: Task Loss Matching versus Direct Matching."** AAAI 2025. arXiv:2412.11299 **[A]**
Training a stitching layer on the task loss can rate distant layers as more similar than matching ones. The paper argues for matching representations directly.
Difference: about similarity measurement, but it supports choosing a direct (regression) fit over a task-loss fit.

**3.6 Bansal, Nakkiran, Barak. "Revisiting Model Stitching to Compare Neural Representations."** arXiv, June 2021 (no venue on page). arXiv:2106.07682 **[A]**
The lower layers of one frozen network are connected to the upper layers of another through a small trainable layer with little loss of accuracy.
Difference: the stitching layer is trained by SGD through the frozen top network.

**3.7 Merullo, Castricato, Eickhoff, Pavlick. "Linearly Mapping from Image to Text Space" (LiMBeR).** ICLR 2023. arXiv:2209.15162 **[A]**
Image representations reach a frozen language model as continuous prompts through a single trained linear projection.
Difference: the map is linear but fitted on the captioning loss by backpropagation through the frozen LM, so that fit is not a convex problem.

**3.8 Peng, Zhang, Wang, Aletras. "StateBridge: Training-free Hidden-state Alignment for Latent Communication in LLM Multi-Agent Systems."** COLM 2026. arXiv:2608.13317 **[A]**
A closed-form orthogonal map sends the sender's final-layer hidden states into the receiver's input space as a continuous prefix. It is best or tied on 22 of 26 model-task pairs.
Difference: between language models only.

**3.9 Sun, Liu, Yan, Wang, Weng. "LLM Agents Already Know When to Call Tools -- Even Without Reasoning" (Probe&Prefill).** NeurIPS 2026. arXiv:2605.09252 **[A]**
A linear probe on pre-generation hidden states decodes tool necessity at AUROC 0.89 to 0.96 across six models, better than the models' own verbal reasoning. Acting on the probe with a prefilled sentence cuts tool calls by 38% for 1.7% accuracy.
Difference: a convex router on frozen hidden states exists; it gates a text tool call, not a spliced network.

**3.10 Choo, Song, Kang, Park. "Structured but Silent: Probing Capability Requirements in LLM Hidden States" (TACIT).** Findings of AACL-IJCNLP 2026. arXiv:2610.08018 **[A][F]**
L2-regularised logistic regression (L-BFGS) on the last prompt token's hidden state decodes eight capability classes at 92.5 to 94.8% joint accuracy in four 7 to 9B models. The same models verbalise the class correctly only 54 to 69% of the time.
Difference: the same kind of router as the claim, without any downstream expert.

**3.11 Sawtell, Masterman, Besen, Brown. "Lightweight Safety Classification Using Pruned Language Models" (LEC).** arXiv, December 2024 (no venue on page). arXiv:2412.13435 **[A]**
Penalised logistic regression on the hidden state of the best intermediate layer of Qwen 2.5 (0.5B, 1.5B, 3B) beats GPT-4o and special-purpose classifiers on safety and prompt-injection detection, with under 100 training examples.
Difference: a classifier, not an interface to another network.

**3.12 Kirichenko, Izmailov, Wilson. "Last Layer Re-Training is Sufficient for Robustness to Spurious Correlations."** ICLR 2023. arXiv:2204.02937 **[A]**
Retraining only the last layer of a frozen network matches or beats specialised methods on spurious-correlation benchmarks.
Difference: this is the precedent for changing a frozen expert's behaviour by refitting its last linear layer; it has no language model and no routing. (That the refit is a logistic regression is my recollection of the paper, not something the abstract states.)

**3.13 Singh, Ravfogel, Herzig, Aharoni, Cotterell, Kumaraguru. "Representation Surgery: Theory and Practice of Affine Steering."** ICML 2024. arXiv:2402.09631 **[A]**
Two affine steering functions are derived that are optimal in the least-squares sense under different constraints.
Difference: least-squares-optimal activation writes exist for language models; here they steer text attributes, not a second network.

**3.14 Zhang, Fang, Zhang, Gao, Li, Dai, Qiao, Li. "Tip-Adapter: Training-free CLIP-Adapter for Better Vision-Language Modeling."** arXiv, November 2021 (no venue on page). arXiv:2111.03930 **[A]**; and **Norelli, Fumero, Maiorca, Moschella, Rodolà, Locatello. "ASIF: Coupled Data Turns Unimodal Models to Multimodal Without Training."** arXiv, October 2022 (no venue on page). arXiv:2210.01738 **[A]**
Tip-Adapter builds adapter weights from a key-value cache of few-shot examples with no backpropagation. ASIF builds a shared image-text space from frozen unimodal encoders and paired data with no training.
Difference: training-free adapters for classification and retrieval, not for coupling an LLM with a policy.

**3.15 Ramesh, Li. "Communicating Activations Between Language Model Agents."** ICML 2025. arXiv:2501.14082 **[A]**
One LLM pauses at a middle layer, merges in another LLM's activation through a fixed function and continues, with no added parameters or training data.
Difference: between language models, with no fitted component at all.

**3.16 Armstrong, Ayoobi, Mukherjee. "Dead Weights, Live Signals: Feedforward Graphs of Frozen Language Models."** arXiv, April 2026 (no venue on page). arXiv:2604.08335 **[A]**
Linear projections between five frozen LLMs are trained jointly by backpropagation through residual-stream hooks (17.6M parameters).
Difference: the contrast case: linear interface, non-convex fit.

**3.17 Ong, Almahairi, Wu, Chiang, Wu, Gonzalez, Kadous, Stoica. "RouteLLM: Learning to Route LLMs with Preference Data."** arXiv, June 2024 (no venue on page). arXiv:2406.18665 **[A]**
Lightweight routers trained on preference data send each query to a stronger or weaker LLM.
Difference: the router reads the query, not the serving LLM's hidden state, and chooses between LLMs.

See also 2.6 (instruction write-back), which has no fitted parameters at all.

Two cautions for the wording of the claim, from me and not from any paper: convexity of each fit does not make the composed system globally optimal, and choices such as the layer, the regularisation strength and the rank are searched, not solved.

---

## Topic 4. Latent injection versus the same information as text, at equal training

Claim under consideration: *at equal training, the latent channel shows no advantage over text.*

**Short answer.** Matched-budget comparisons exist and disagree. The closest published comparison for a non-language expert (LLAMIA, on a frozen chess network) finds a clear and growing advantage for the latent channel. Between language models, three 2026 papers find that text matches or beats latent. I found no paper that trains soft prompts or prefix vectors on the text side for a non-language expert's state under a matched budget.

**4.1 LLAMIA** (see 2.4). EMNLP 2026. arXiv:2609.00474 **[A][F]**
LLAMIA-Verb is "identical to LLAMIA except that the subagent's outputs reach the LLM as text rather than latent tokens", with the same 14B backbone, the same frozen Lc0 BT4 and the same reinforcement-learning recipe and budget. Latent wins on every task (move matching 53 against 45, commentary G-eval 0.75 against 0.40, rationale BLEU-2 45.8 against 33.2), and the paper says this "verbalization debt" grows during training and persists from 4B to 14B.
Difference: the opposite conclusion in the nearest domain, with the LLM trained rather than frozen and tasks that need rich state (difficulty, interest, commentary) rather than a single move or label. I did not find explicit step counts for the two arms in the part of the text I read.

**4.2 Bicameral Model, v2** (see 2.7). arXiv:2605.11167 **[A][F]**
Text tool-use baselines are trained with LoRA on the same frozen models with matched trainable parameters (about 17.0M against 16.9M), data and epochs. Text wins on arithmetic (99.98% single model and 98.43% two agents, against 95.7% for coupling), GSM8K (49.0 and 46.7 against 36.2) and GSM8K-IRL (32.4 and 31.1 against 15.0); latent wins on ZebraLogic (64.7 against about 30) and GeneralZebra (93.2 against about 57).
Difference: this already is a matched-budget result in which text beats latent when the payload is, in the authors' words, "a short, exactly serializable payload"; both ends are language models and the text side uses LoRA, not soft prompts.

**4.3 Tao, Wang, Liu, Xu. "LatentCommBench: Benchmarking and Diagnosing Latent Communication in Multi-Agent LLM Systems."** arXiv, December 2026 (no venue on page). arXiv:2612.03355 **[A][F]**
Seven training-free and learned latent communication methods are compared with single-model and text baselines under unified cost accounting. None beats text on average, and the best learned interface trails two-agent text by 11.81 points (69.45 against 81.27) while sending about 12,700 times the payload.
Difference: language models only, and the text baseline is an untrained prompted workflow while the latent interfaces are trained, so the budget is not matched; the mismatch favours latent, and latent still loses.

**4.4 Wenzel. "Latent Communication Between Language Model Agents: Channels, Alignment, and the Limits of Text."** arXiv, 2026 (no venue on page). arXiv:2607.14103 **[A]**
An SAE-sparse latent channel preserves more probe-measured information than text (99.4% against 80.4%), but on cross-lingual concept tasks the latent channel matches text and never exceeds it, and adding latent features to text gives no benefit. The author calls the result negative for the starting hypothesis.
Difference: language models only; the abstract does not say that training was matched. (The fetch reported a submission date of 6 May 2026, which does not fit a 2607 identifier; treat the date as unconfirmed.)

**4.5 Coda-Forno, Zhao, Zhang, Tamboli, Li, Fan, Zhang, Schulz, Tseng. "Exploring System 1 and 2 communication for latent reasoning in LLMs."** arXiv, October 2025 (no venue on page). arXiv:2510.00494 **[A]**
Under matched latent-token budgets on GPT-2 and Qwen-3, a single-model soft-embedding baseline nearly matches the best dual-model latent design and beats the other. Larger latent budgets do not help.
Difference: compares latent designs with a soft-embedding baseline for reasoning; there is no non-language expert and no text arm carrying the same information.

**4.6 Perozzi, Fatemi, Zelle, Tsitsulin, Kazemi, Al-Rfou, Halcrow. "Let Your Graph Do the Talking: Encoding Structured Data for LLMs" (GraphToken).** arXiv, February 2024 (no venue on page). arXiv:2402.05862 **[A][F]**
A trained graph encoder emits soft tokens for a frozen LLM and beats text encodings of the same graph by up to 73 points on GraphQA (node count 0.996 against 0.217 zero-shot). A soft-prompt baseline is included.
Difference: latent wins by a wide margin, but the comparison is not matched: the text encodings are untrained prompts and the soft-prompt baseline "does not have access to the graph information".

**4.7 Queen** (see 2.3). arXiv:2610.03695 **[A][F]**
An ablation removes the Lc0 encoder and gives the LM a dictionary-form board with the same information as the FEN, under the same domain-adaptation curriculum. It reaches 9.7% on tactics and a floor Elo, against 73.9% and 1724 Elo with the encoder.
Difference: equal curriculum and latent wins by a wide margin, but the text arm holds the raw position, not the expert's computed state or output, so it tests "expert against no expert" more than "latent against text".

**4.8 Inter-Model Semantic Hub** (see 3.1). arXiv:2611.05401 **[A][F]**
The same DNA given to the LLM as letters stays at chance (real minus shuffled between -0.3 and +0.3 points), while the closed-form latent write gains 17 to 26 points. With the gene symbol written as text, accuracy is 40.9 to 58.7%.
Difference: the text arm here is raw input the LLM cannot read, so latent wins trivially; with the informative text (the gene symbol), text is at least as good as the latent write, which agrees with the claim.

**4.9 Ramesh and Li** (see 3.15) **[A]** and **StateBridge** (see 3.8) **[A]**
Both report that training-free latent communication between LLMs beats natural-language communication (up to 27.0% in the first; best or tied on 22 of 26 pairs in the second).
Difference: neither arm is trained, so these say nothing about equal training; LatentCommBench (4.3) disputes this line of results.

**4.10 Berrios, Mittal, Thrush, Kiela, Singh. "Towards Language Models That Can See: Computer Vision Through the LENS of Natural Language."** arXiv, June 2023 (no venue on page). arXiv:2306.16410 **[A]**
A frozen LLM reasons over text descriptions produced by independent vision modules and performs competitively with much larger trained multimodal systems, with no multimodal training.
Difference: an untrained text channel against trained latent systems of different size; supportive of text, not a matched comparison.

AI Mindmeld (2.8) argues that text is a bottleneck but, in its abstract, measures no text baseline.

---

## Topic 5. Routing accuracy of linear probes on LLM hidden states against LLM size and layer depth

**Short answer.** Published. A 2026 preprint has the scaling law in its title (5.1), a COLM 2026 paper studies intent classification from frozen features across seven LLMs from 1B to 32B (5.2), and per-layer logistic-regression routers are reported in several papers (5.3 to 5.7). Among what I opened, no paper sweeps size and depth together for intent routing, and none goes below 0.5B parameters.

**5.1 Nordby, Pais, Parrack. "Linear Probe Accuracy Scales with Model Size and Benefits from Multi-Layer Ensembling."** arXiv, April 2026 (no venue on page). arXiv:2604.13386 **[A]** (the full-text fetch failed)
Across 12 models from 0.5B to 176B parameters, linear-probe accuracy for detecting deceptive outputs improves by about 5% AUROC per tenfold increase in parameters (R = 0.81). The best layer varies across models and tasks because the direction rotates gradually across layers, and ensembles over layers recover cases where single-layer probes fail.
Difference: the task is deception detection, not intent routing, but the size and depth statements are the same kind of result.

**5.2 Chen, Yang, Hayou. "Training-Free versus Training-Based Intent Classification in LLMs: Accuracy, Robustness, and Failure Modes."** COLM 2026. arXiv:2608.02415 **[A][F]**
Intent classification for routing (mathematics, code, general text; programming language; natural language; mathematical subfield) is compared between training-free statistics of internal representations and trained heads (linear probe, MLP) on frozen last-block features, for seven Qwen3 and Llama models from 1B to 32B. Easy tasks saturate for every model (above 98%); on out-of-distribution MATH500 the linear probe goes 71.5% (1B), 83.0% (8B), 87.5% (32B); on seven-way subfield classification 8B and 32B are within about a point.
Difference: this is the routing claim across model size already; it reads the last block only, so the depth axis for trained probes is missing.

**5.3 TACIT** (see 3.10). arXiv:2610.08018 **[A][F]**
A logistic-regression probe is trained at every layer and the best is chosen per axis; for Llama 3.1 8B the best layers are 7, 14 and 16 of 32 (22 to 50% relative depth), with 97 to 99% accuracy per axis.
Difference: depth is analysed, size is not: all four models are 7 to 9B, and the authors say larger models are untested.

**5.4 Probe&Prefill** (see 3.9). arXiv:2605.09252 **[A]**
Tool necessity is linearly decodable at AUROC 0.89 to 0.96 across six models.
Difference: reports a range across models, not a size or depth law.

**5.5 Cheng, Fan, JafariRaviz, Rezaei, Feizi. "Model-Adaptive Tool Necessity Reveals the Knowing-Doing Gap in LLM Tool Use."** NeurIPS 2026. arXiv:2605.14038 **[A]**
Probes show that a model's belief that a tool is needed and its decision to call one are both decodable but diverge in late layers.
Difference: a layer-wise result about tool routing in four models, with no size axis.

**5.6 Li, Li, Dong, Zhang, Zhang, Liu, Wang, Tang, Liu. "Adaptive Tool Use in Large Language Models with Meta-Cognition Trigger" (MeCo).** ACL 2025. arXiv:2502.12961 **[A]**
A fine-tuning-free score read from the model's representation space decides when to call a tool.
Difference: an early probe-as-router paper; no size or depth sweep in the abstract.

**5.7 LEC** (see 3.11). arXiv:2412.13435 **[A]**
For Qwen 2.5 at 0.5B, 1.5B and 3B, intermediate layers usually beat the final layer for logistic-regression classification.
Difference: three small sizes and a depth finding, for safety classification.

**5.8 Meyoyan, Del Corro. "A BERTology View of LLM Orchestrations: Token- and Layer-Selective Probes for Efficient Single-Pass Classification."** ACL 2026 (long papers, pp. 42226-42239). arXiv:2601.13288 **[A]**; https://aclanthology.org/2026.acl-long.1955/ **[O]**
Probes that select over the whole token-by-layer grid of a serving LLM (Llama-3.2-3B, GPT-OSS-20B, Qwen3-30B-A3B) beat logit-only reuse and compete with larger task-specific classifiers on safety and sentiment.
Difference: argues against fixing one layer; the probes are attention-based with up to 35M parameters, not linear.

**5.9 Saglam, Kassianik, Nelson, Weerawardhena, Singer, Karbasi. "Large Language Models Encode Semantics and Alignment in Linearly Separable Representations."** IJCNLP-AACL (per arXiv Comments). arXiv:2507.09709 **[A]**
Across 11 autoregressive models, topic-level semantics lie in linearly separable low-dimensional subspaces, more so in deeper layers. An MLP probe on final-layer states works as a guardrail.
Difference: topic separability by depth across many models; not framed as routing.

**5.10 Jin, Yu, Huang, Zeng, Wang, Hua, Zhao, Mei, Meng, Ding, Yang, Du, Zhang. "Exploring Concept Depth: How Large Language Models Acquire Knowledge and Concept at Different Layers?"** COLING 2025. arXiv:2404.07066 **[A]**
Layer-wise probing of Gemma, LLaMA and Qwen models shows that simple tasks are decodable in shallow layers and harder ones need deeper layers.
Difference: the general depth result; tasks are factual, emotional and inferential, not routing.

**5.11 Skean, Arefin, Zhao, Patel, Naghiyev, LeCun, Shwartz-Ziv. "Layer by Layer: Uncovering Hidden Representations in Language Models."** ICML 2025. arXiv:2502.02013 **[A]**
Across 32 embedding tasks, intermediate layers often give better features than the final layer.
Difference: embedding benchmarks, not routing.

**5.12 Tamoyan, Dutta, Gurevych. "Factual Self-Awareness in Language Models: Representation, Robustness, and Scaling."** arXiv, May 2025 (no venue on page). arXiv:2505.21399 **[A]**
Linear features in the residual stream predict whether the model will recall a fact; the signal peaks in intermediate layers, and scaling experiments span model sizes.
Difference: a different target; the abstract gives no model names or sizes.

**5.13 Gurnee, Tegmark. "Language Models Represent Space and Time."** arXiv, October 2023 (no venue on page). arXiv:2310.02207 **[A]**
Linear probes recover spatial and temporal coordinates from Llama-2 activations.
Difference: the abstract makes no statement about model size or depth, so I do not cite it for scaling.

---

## UNVERIFIED (do not cite without checking)

Not opened, or opened and unreadable:

- Davis, Sukthankar, "Scaling Effects on Latent Representation Edits in GPT Models (Student Abstract)", AAAI 2025. Search result only; the PDF at ial.eecs.ucf.edu returned HTTP 503.
- A preprints.org manuscript (202611.1279) that a search summary describes as a bit-matched comparison of latent and text communication. The page returned only a bot-protection banner.
- "The Calls are Coming from Inside the Model: Investigating Probe-based Detection of Tool-Calling Errors in LLMs" (NeurIPS 2026 listing, said to cover 18 tool-calling LLMs); arXiv:2604.01202 (linear probe decodes tool-calling decisions before generation); "Beyond the Black Box: Interpretability of Agentic AI Tool Use" (arXiv:2605.06890). Search results only.
- A Pythia-based probing study (70M to 12B) and a Big Five personality probing study with weak size dependence, both mentioned in a search summary without identifiers I could match.
- LangSteer (arXiv:2612.04646), DREAMSTEER (arXiv:2607.02865), PreFlight (arXiv:2612.12919), arXiv:2606.12299. Titles from a search on steering frozen robot policies.
- Language-driven difficulty adjustment: Volden, Grbic, Burelli (2023); Rorato et al. (SBGames 2024); Aşkın (Acta Infologica 2025); "LLMs May Not Be Human-Level Players, But They Can Be Testers" (arXiv:2410.02829). Search results only.
- Closed-form maps cited by Fatehi (3.1) and not opened: Zhou et al. 2026, Huang et al. 2025, Lee et al. 2025, Gorbett and Jana 2026 (ridge), Piepereit 2026, Peng et al. 2026, Chen et al. 2025, Oozeer et al. 2025, Jha et al. 2025, Heyden et al. 2026 (CAST), Cheng et al. 2026, Ardoin et al. 2026.
- "Intent Detection in the Age of LLMs" (arXiv:2410.01627), "LLM Chess" (arXiv:2512.01992), Latent-LoRA (Findings of EMNLP 2026), ARIADNE (arXiv:2606.19079), CaLLM (arXiv:2610.36994), "Training-Free Dynamic Upcycling of Expert Language Models" (arXiv:2603.29765), RidgeFill (arXiv:2611.09709). Search results only.

Details that come from a search snippet and not from a page I read:

- Maia-2 treating 27% of positions monotonically across skill against 1% for Maia-1.
- Maia-3 setting skill by blending two learned rating vectors.
- The Sandmann et al. steering vectors being one 768-dimensional gradient-averaged vector per concept and layer.
- StateBridge's ablation in which ridge regression in place of Procrustes lowers the average from 82.4% to 74.9%.
- Probe&Prefill's probe being an L2-regularised logistic regression over concatenated all-layer features. The same snippet gave a 48% reduction in tool calls where the abstract says 38%; I used the abstract.
- The least-squares initialisation in Csiszárik et al.
- "Out of Book" naming adaptation of rating embeddings or last layers as future work.

Venues I believe exist but did not see on a page: Allie at ICLR 2025; Bansal et al. at NeurIPS 2021; Tip-Adapter at ECCV 2022; GraphToken at ICML 2024; RouteLLM at ICLR 2025; Transcendence at NeurIPS 2024; Gurnee and Tegmark at ICLR 2024; McGrath et al. in PNAS (DOI on the arXiv page only).

Other limits: UniMaia's text mentions a "frozen 3B-parameter LLM backbone" in its limitations section, which does not obviously match the Lc0 description, and I read only the first 100,000 characters. The full text of Nordby et al. (5.1) could not be fetched, so its entry rests on the abstract.

---

## Assessment of the five claims

Claim 1, in its narrow form, looks new: I found no paper that makes a frozen single-band Maia network imitate another rating band through a small internal write and scores it on rating-labelled human games. It is not new in spirit. UniMaia retargets a frozen Lc0 policy across ratings with a trained side branch and compares with Maia-1 and Maia-2 on rated games; "Playing Dumb" changes Maia-2's skill behaviour by refitting only the final linear layer of a frozen backbone and by feature steering; Karvonen adds a skill vector. The honest framing is a cheaper and more local mechanism than those, and the result has to be read against two published reference points: Maia's own cross-band matrix, where the unmodified 1900 network already scores 46% on 1100-rated moves against a best of just over 52%, and Maia-2 or Maia-3, which get rating conditioning by training. Sampling temperature is a free baseline that should be reported.

Claim 2 is incremental. Language control of a frozen chess policy's strength is already published (UniMaia), and frozen-VLM steering of frozen robot policies with no training is published (VLS, instruction write-back). What I did not find is a frozen generating LLM whose own hidden state steers a frozen game network with neither fine-tuned; that combination is the contribution, and it should be stated as that and no wider.

Claim 3 is incremental. Closed-form, gradient-free transfer from a frozen non-language model into a frozen LLM's middle layers was published in October 2026 (Fatehi), closed-form stitching dates from 2023 (Maiorca et al.), and logistic-regression routers on frozen hidden states are routine. The all-convex combination of router, read and write for a non-language expert appears to be new as a stated design property. The paper should not claim to be the first gradient-free interface.

Claim 4 is partly published and partly contradicted. That text matches or beats a latent channel under matched budgets is already reported between language models (Bicameral v2 on arithmetic and GSM8K; LatentCommBench; Wenzel). For a non-language expert the nearest published comparison, LLAMIA on a frozen chess network with the same backbone and training recipe, finds the opposite, and Queen's text-board ablation also favours latent. The claim is defensible only when scoped to this setting (frozen LLM, small budget, expert information that is short and exactly serialisable) and it must cite LLAMIA as the counter-result. The specific control of soft prompts on the text side for a non-language expert's state is something I did not find elsewhere.

Claim 5 is already published in general form. Probe accuracy rising with model size and peaking at intermediate depth is documented (Nordby et al.; Chen, Yang and Hayou for intent classification from 1B to 32B; TACIT, LEC, Concept Depth and Layer by Layer for depth). A size-by-depth table for routing to an expert is a confirmation and should be presented as one. The only gap I saw is the regime below 0.5B parameters, if the paper's models are that small.
