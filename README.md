# Encyclopedia AI: the Interactive ML Atlas

**815 concepts of statistics, machine learning and AI, one page each, and every one has a live lab you can play with.**
From coin flips (1713) to GraphRAG, reasoning models and world models (2026).

![A page of the atlas: plain-language intuition and formulas on the left, a live Gaussian process lab on the right](docs/page-dark.webp)

No install, no build step, no internet connection needed: download it and open `index.html`.

## What is on a page

- **The intuition:** the idea in plain language, and how it works step by step.
- **The lesson:** history, formulas, and under every formula an explanation in words with each symbol defined.
- **The lab:** live graphics with sliders, menus and buttons. Models train in your browser while you watch.
- **Try this:** experiments with the lab that show the point of the method, and where it fails.
- **The Python code:** a short script that computes the same graphics with NumPy and Matplotlib, in the folder of the page.
- **Tooltips:** more than 3,300 technical terms. Hover over an underlined word to see its definition.

![Labs: decision tree, MCMC, community detection, attention, GAN, linear regression](docs/labs-dark.webp)

## Start

```bash
git clone https://github.com/ilijavishinov/encyclopedia-ai.git
cd encyclopedia-ai
xdg-open index.html          # macOS: open index.html   Windows: start index.html
```

On the start page you can search all topics (press `/`), browse the timeline, or follow the learning path from area to area. The area buttons above the list show just that area. On a page, **Alt + ← / →** goes to the previous or next topic, and the **Theme** button switches between auto, light, gray (one even grey, easy on the eyes) and dark. Names of researchers are hidden behind "a researcher": point at the words to see who it is, or press the **Names** button to show them all. Paper titles in the references link to the paper on arXiv or by its DOI, and so does pointing at "researchers" in a reference.

## Three centuries at a glance

Every dot is a topic, placed in the year the idea appeared. On the start page you can point at a dot to see what it is, and click it to open the page. The years before 1950 are squeezed together to leave room for the busy recent decades.

![Timeline of all topics in 33 areas, from 1700 to 2026: probability and statistics first, machine learning from the 1990s, language models and agents after 2020](docs/timeline.webp)

## Topics

33 areas, in the order of the learning path:

| Area | Pages | For example |
|---|---|---|
| [Probability & Statistics](topics/01-probability-statistics) | 48 | [The Normal (Gaussian) distribution](topics/01-probability-statistics/normal), [Law of Large Numbers & Central Limit Theorem](topics/01-probability-statistics/clt), [Q–Q plots](topics/01-probability-statistics/qq-plots) |
| [Statistical Inference & Experiments](topics/02-statistical-inference) | 41 | [Hypothesis tests, p-values & power](topics/02-statistical-inference/hypothesis-testing), [Confidence intervals & Student's t](topics/02-statistical-inference/confidence-intervals), [A/B testing end to end: plan, check, read, decide](topics/02-statistical-inference/ab-testing) |
| [Transformations & Dim. Reduction](topics/03-transformations-dimension-reduction) | 24 | [Principal Component Analysis](topics/03-transformations-dimension-reduction/pca), [t-SNE: nonlinear embedding](topics/03-transformations-dimension-reduction/tsne), [Fourier series & the frequency domain](topics/03-transformations-dimension-reduction/fourier) |
| [Numerical Methods & Optimization](topics/04-numerical-methods-optimization) | 27 | [Automatic differentiation: forward and reverse mode](topics/04-numerical-methods-optimization/autodiff), [Linear programming: simplex & interior-point methods](topics/04-numerical-methods-optimization/linear-programming), [Genetic algorithms](topics/04-numerical-methods-optimization/genetic-algorithms) |
| [Statistical Models](topics/05-statistical-models) | 27 | [Linear regression & least squares](topics/05-statistical-models/linear-regression), [Generalized linear models (GLM)](topics/05-statistical-models/glm), [Survival analysis: Kaplan–Meier & Cox](topics/05-statistical-models/survival-analysis) |
| [Time Series & Forecasting](topics/06-time-series-forecasting) | 18 | [Autoregressive time series (AR / ARMA)](topics/06-time-series-forecasting/time-series), [ARIMA & SARIMA: the Box–Jenkins recipe](topics/06-time-series-forecasting/arima-sarima), [Deep forecasting models: DeepAR, N-BEATS, PatchTST](topics/06-time-series-forecasting/deep-forecasting) |
| [Causal Inference](topics/07-causal-inference) | 14 | [Causal inference: confounding & adjustment](topics/07-causal-inference/causal-inference), [Potential outcomes: the Rubin causal model](topics/07-causal-inference/potential-outcomes), [Synthetic control](topics/07-causal-inference/synthetic-control) |
| [Markov & Monte Carlo](topics/08-markov-monte-carlo) | 23 | [Markov chains & stationary distributions](topics/08-markov-monte-carlo/markov-chains), [MCMC: Metropolis–Hastings, Gibbs & HMC](topics/08-markov-monte-carlo/mcmc), [Hidden Markov models & Viterbi](topics/08-markov-monte-carlo/hmm) |
| [Bayesian Methods](topics/09-bayesian-methods) | 24 | [Gaussian processes](topics/09-bayesian-methods/gaussian-process), [Hierarchical models & partial pooling](topics/09-bayesian-methods/hierarchical-models), [Bayesian neural networks](topics/09-bayesian-methods/bayesian-neural-networks) |
| [Information & Learning Theory](topics/10-information-learning-theory) | 22 | [Entropy, cross-entropy & KL divergence](topics/10-information-learning-theory/information-theory), [PAC learning: how many examples are enough?](topics/10-information-learning-theory/pac-learning), [VC dimension: how many points can a class shatter?](topics/10-information-learning-theory/vc-dimension) |
| [Classical Machine Learning](topics/11-classical-machine-learning) | 29 | [Decision trees (CART)](topics/11-classical-machine-learning/decision-trees), [Support vector machines & kernels](topics/11-classical-machine-learning/svm), [Gradient boosting](topics/11-classical-machine-learning/gradient-boosting) |
| [Clustering & Anomaly Detection](topics/12-clustering-anomaly-detection) | 22 | [k-Means clustering](topics/12-clustering-anomaly-detection/kmeans), [DBSCAN](topics/12-clustering-anomaly-detection/dbscan), [Anomaly detection (iForest, LOF)](topics/12-clustering-anomaly-detection/anomaly-detection) |
| [Recommenders & Ranking](topics/13-recommenders-ranking) | 10 | [Collaborative filtering: user & item kNN](topics/13-recommenders-ranking/collaborative-filtering), [Matrix factorization (recommenders)](topics/13-recommenders-ranking/matrix-factorization), [Two-tower retrieval models](topics/13-recommenders-ranking/two-tower-retrieval) |
| [Data Science Practice & MLOps](topics/14-data-science-mlops) | 28 | [The data science workflow](topics/14-data-science-mlops/data-science-workflow), [Feature scaling & normalization](topics/14-data-science-mlops/feature-scaling), [Monitoring & drift detection: PSI, KS and late labels](topics/14-data-science-mlops/drift-monitoring) |
| [Evaluation & Interpretability](topics/15-evaluation-interpretability) | 48 | [Classification metrics: ROC & PR](topics/15-evaluation-interpretability/classification-metrics), [Cross-validation](topics/15-evaluation-interpretability/cross-validation), [Shapley values & SHAP](topics/15-evaluation-interpretability/shap) |
| [Fairness, Privacy & Robustness](topics/16-fairness-privacy-robustness) | 10 | [Fairness metrics: what does "treated equally" mean?](topics/16-fairness-privacy-robustness/fairness-metrics), [Differential privacy: hide one person, keep the statistics](topics/16-fairness-privacy-robustness/differential-privacy), [Federated learning: train together, keep the data at home](topics/16-fairness-privacy-robustness/federated-learning) |
| [Reinforcement Learning](topics/17-reinforcement-learning) | 24 | [Markov decision processes & Q-learning](topics/17-reinforcement-learning/mdp-rl), [Deep Q-networks (DQN)](topics/17-reinforcement-learning/dqn), [PPO](topics/17-reinforcement-learning/ppo) |
| [Neural Networks](topics/18-neural-networks) | 27 | [Multilayer perceptrons & backpropagation](topics/18-neural-networks/mlp), [Convolutional neural networks](topics/18-neural-networks/cnn), [RNNs, vanishing gradients & LSTM](topics/18-neural-networks/rnn-lstm) |
| [Training Deep Networks](topics/19-training-deep-networks) | 27 | [Normalization: BatchNorm, LayerNorm, RMSNorm](topics/19-training-deep-networks/normalization), [Learning-rate schedules (warmup, cosine, WSD)](topics/19-training-deep-networks/lr-schedules), [Knowledge distillation](topics/19-training-deep-networks/knowledge-distillation) |
| [Computer Vision](topics/20-computer-vision) | 16 | [Object detection](topics/20-computer-vision/object-detection), [Semantic & instance segmentation](topics/20-computer-vision/image-segmentation), [Style transfer](topics/20-computer-vision/style-transfer) |
| [Language & Speech](topics/21-language-speech) | 13 | [Byte-pair encoding tokenization](topics/21-language-speech/tokenization), [Sentiment analysis](topics/21-language-speech/sentiment-analysis), [Machine translation: from word alignment to neural networks](topics/21-language-speech/machine-translation) |
| [Graphs & Graph Neural Networks](topics/22-graphs-graph-neural-networks) | 49 | [Shortest paths: Dijkstra, A*, Bellman–Ford](topics/22-graphs-graph-neural-networks/shortest-paths), [Graph neural networks (GCN)](topics/22-graphs-graph-neural-networks/gnn), [Leiden algorithm & hierarchical communities](topics/22-graphs-graph-neural-networks/leiden-algorithm) |
| [Knowledge Graphs & Ontologies](topics/23-knowledge-graphs-ontologies) | 26 | [Knowledge graphs & triples](topics/23-knowledge-graphs-ontologies/knowledge-graphs), [Ontologies & RDFS](topics/23-knowledge-graphs-ontologies/rdfs-ontologies), [Description logic & OWL reasoning](topics/23-knowledge-graphs-ontologies/description-logic-owl) |
| [Transformer Architectures](topics/24-transformer-architectures) | 28 | [Attention & the Transformer](topics/24-transformer-architectures/attention), [Mixture of Experts](topics/24-transformer-architectures/moe), [State-space models (S4 / Mamba)](topics/24-transformer-architectures/ssm) |
| [LLM Pretraining & Alignment](topics/25-llm-pretraining-alignment) | 27 | [Scaling laws & compute-optimal training](topics/25-llm-pretraining-alignment/scaling-laws), [RLHF, reward models & DPO](topics/25-llm-pretraining-alignment/rlhf), [GRPO and RL with verifiable rewards](topics/25-llm-pretraining-alignment/grpo) |
| [LLM Inference & Serving](topics/26-llm-inference-serving) | 13 | [Prefill vs decode](topics/26-llm-inference-serving/prefill-decode), [Speculative decoding](topics/26-llm-inference-serving/speculative-decoding), [Quantization (INT8, INT4, NF4, FP4)](topics/26-llm-inference-serving/quantization) |
| [Retrieval, RAG & GraphRAG](topics/27-retrieval-rag-graphrag) | 38 | [Retrieval-augmented generation (RAG)](topics/27-retrieval-rag-graphrag/rag), [Hybrid search & rank fusion](topics/27-retrieval-rag-graphrag/hybrid-search), [GraphRAG: community summaries for whole-corpus questions](topics/27-retrieval-rag-graphrag/graphrag) |
| [Prompting, Agents & Reasoning](topics/28-prompting-agents-reasoning) | 21 | [Chain-of-thought prompting](topics/28-prompting-agents-reasoning/chain-of-thought), [LLM agents and tool use (ReAct)](topics/28-prompting-agents-reasoning/llm-agents), [Reasoning models (o1/R1-style): learning how long to think](topics/28-prompting-agents-reasoning/reasoning-models) |
| [LLM Evaluation, Safety & Interpretability](topics/29-llm-evaluation-safety) | 34 | [Modern LLMs compared: scorecards & differences](topics/29-llm-evaluation-safety/llm-landscape), [LLM benchmarks: floors, ceilings and saturation](topics/29-llm-evaluation-safety/llm-benchmarks), [Safety evaluations & red teaming: refusals, jailbreaks & judges](topics/29-llm-evaluation-safety/red-teaming) |
| [Modern Generative Models](topics/30-generative-models) | 23 | [Diffusion models & guidance](topics/30-generative-models/diffusion), [Variational autoencoders](topics/30-generative-models/vae), [Generative adversarial networks](topics/30-generative-models/gan) |
| [Self-Supervised & World Models](topics/31-self-supervised-world-models) | 10 | [Masked autoencoders (MAE)](topics/31-self-supervised-world-models/mae), [JEPA: predicting in representation space](topics/31-self-supervised-world-models/jepa), [World models: learning to imagine](topics/31-self-supervised-world-models/world-models) |
| [Multimodal Models](topics/32-multimodal-models) | 9 | [Vision-language models: giving an LLM eyes](topics/32-multimodal-models/vision-language-models), [Text-to-image models: from prompt to picture](topics/32-multimodal-models/text-to-image-models), [Speech recognition: from sound to text](topics/32-multimodal-models/speech-recognition) |
| [Scientific & Specialized ML](topics/33-scientific-specialized-ml) | 14 | [Physics-informed neural networks](topics/33-scientific-specialized-ml/physics-informed-nn), [Protein structure prediction: contacts & folding](topics/33-scientific-specialized-ml/protein-structure-prediction), [Weather & climate ML: learned forecasts](topics/33-scientific-specialized-ml/weather-climate-ml) |

The [LLM landscape](topics/29-llm-evaluation-safety/llm-landscape) page compares current language models with their scorecards and shows how they differ.

## Run the Python scripts

Every script stands alone. The knobs are the variables at the top: change one and run it again.

```bash
pip install -r requirements.txt          # NumPy, SciPy, Matplotlib
python topics/18-neural-networks/mlp/mlp.py
```

```
topics/18-neural-networks/mlp/
  index.html     the page
  mlp.py         the Python script
  figure.webp    the figure that the script draws (shown on the page)
  python.js      the script and its output, formatted for the page (generated)
```

## How far you can trust it

The site was built with an AI assistant (Claude Code). Every page is tested automatically, and the claims in the "Try this" boxes were checked by running the labs. Subject experts have **not** reviewed the texts, and some historical details and references were written from memory. If you need a fact for your work, look it up in the cited source. Corrections are welcome: please open an issue.

- Labs use small toy datasets so that everything trains in real time in the browser. The qualitative behaviour (overfitting, double descent, mode collapse, vanishing gradients, codebook collapse, reward over-optimization, compounding agent errors, …) is the point, not benchmark numbers. The claims in each "Try this" box were checked by running the lab headlessly; where a toy setting behaves differently from the textbook story (e.g. the lottery-ticket gap, confidence-ordered unmasking in diffusion LMs, Muon on well-conditioned problems), the page says so.
- Some labs use hand-built or exact components instead of trained networks, and say so on the page. Examples: hand-wired attention heads, a hand-wired LSTM cell, the exact optimal denoiser on the diffusion page, count-based "heads" on the multi-token-prediction page, an exact posterior denoiser on the diffusion-LM page, and a toy concept-embedding model on the RAG page.
- The scaling-laws page uses the published Chinchilla parametric fit (E = 1.69, A = 406.4, B = 410.7, α = 0.34, β = 0.28).
- **The LLM landscape page is a snapshot** (late 2026) compiled from public leaderboards (LMArena, Artificial Analysis), vendor model cards and architecture write-ups. Model names, scores and specs change quickly; treat its numbers as approximate, and check the cited sources for current figures.

## Change or add pages

<details>
<summary>Project layout</summary>

```
index.html              start page: search, timeline, all topics
glossary.html           every term with its definition and page
checklist.html          list of all planned topics, with the built ones marked
topics/<area>/<slug>/   one folder per topic
assets/topics.js        register of all areas and topics
assets/glossary.js      the terms behind the tooltips
assets/lib.js           shared library: math, random numbers, plots, controls, animation
assets/nn.js, tree.js   small neural networks and decision trees in plain JavaScript
assets/style.css        layout, light, gray and dark theme
assets/vendor/katex/    KaTeX, for the formulas
tools/newpage.py        create a page and register it
tools/names.py          hide the names of researchers (run after adding or changing a page)
tools/paper_links.py    link the papers in the references (run with --lookup --byline after adding pages)
tools/add_glossary.py   add terms (edit_glossary.py changes them)
tools/build_python.py   run the Python scripts and put their figure and output on the pages
tools/typical.py        find example data that happens to be unusual
tools/smoke_test.py     open pages in headless Chrome and report errors
tools/probe.py          measure a lab without opening a browser window
.claude/skills/         the full guide for writing a page
```

</details>

<details>
<summary>Structure of a page, and the steps to add one</summary>

Every lesson follows the same structure, so new pages should too:

```html
<div class="intuition"><b>The intuition</b><p>…plain language…</p>
  <div class="how-title">How it works, step by step</div><ol class="how"><li>…</li></ol></div>
<h2>History</h2> <p>…</p>
$$ formula $$
<span class="fx"><b>In words:</b> what it says… <span class="sym">$x$ — meaning</span></span>
<div class="callout try"><b>Try this</b><ul><li>…</li></ul></div>
<div class="refs">References: …</div>
```

Use `&lt;` / `&gt;` for `<` / `>` inside math. `L.controls`, `L.Plot`, `L.readout`, `L.legend`, `L.loop` and `L.playButton` cover almost all lab needs.

### Steps

1. Write the page in the compact format of `tools/newpage.py` (described at the top of that file). It creates the folder, registers the topic and tags the checklist.
2. Add new technical terms with `tools/add_glossary.py`.
3. Write `<slug>.py` in the same folder and publish it: `.venv/bin/python tools/build_python.py <slug>`.
4. Run the smoke test on the page.

The full guide, with the lesson structure and the lab rules, is `.claude/skills/atlas-page/SKILL.md`.

</details>

<details>
<summary>Tests</summary>

```bash
python3 tools/smoke_test.py                              # every page
python3 tools/smoke_test.py knn svm --shots /tmp/shots   # some pages, with screenshots
python3 tools/smoke_test.py --autoplay                   # also press every ▶ button
```

Needs `google-chrome` or `chromium`.

</details>

## Credits

Formulas are drawn with [KaTeX](https://katex.org) (MIT License, included in `assets/vendor/katex/`). The methods belong to the authors named on each page.
