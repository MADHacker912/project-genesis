# Research References & Authoritative Literature Map

Every reference below is categorized across Project Genesis's **15 core research domains** and explicitly tagged:
- **`[Established]`** — Peer-reviewed or broadly validated foundational technique in machine learning.
- **`[Experimental / Active Research]`** — Recent or frontier proposal requiring careful ablation and validation before relying on it in production.

All URLs and identifiers were verified during Phase 0 research.

---

## 1. Neural Network Fundamentals
- **`[Established]`** He, K., Zhang, X., Ren, S., & Sun, J. (2015). *Deep Residual Learning for Image Recognition*. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) — Established skip/residual connections enabling stable gradient propagation across deep networks.

## 2. Backpropagation & Gradient Descent
- **`[Established]`** Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). *Learning representations by back-propagating errors*. Nature 323, 533–536. [DOI:10.1038/323533a0](https://doi.org/10.1038/323533a0) — Foundational paper establishing backpropagation for training multi-layer neural networks.
- **`[Established]`** Loshchilov, I., & Hutter, F. (2017/2019). *Decoupled Weight Decay Regularization* (`AdamW`). [arXiv:1711.05101](https://arxiv.org/abs/1711.05101) — Showed L2 regularization and weight decay differ in adaptive optimizers, introducing AdamW as the standard LLM optimizer.

## 3. Tokenization Algorithms
- **`[Established]`** Sennrich, R., Haddow, B., & Birch, A. (2016). *Neural Machine Translation of Rare Words with Subword Units*. [arXiv:1508.07909](https://arxiv.org/abs/1508.07909) — Adapted Byte-Pair Encoding (BPE) for open-vocabulary NLP subword tokenization.
- **`[Established]`** Kudo, T. (2018). *Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates*. [arXiv:1804.10959](https://arxiv.org/abs/1804.10959) — Introduced Unigram language-model subword tokenization and probabilistic segmentation.
- **`[Established]`** Kudo, T., & Richardson, J. (2018). *SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing*. [arXiv:1808.06226](https://arxiv.org/abs/1808.06226) — Language-agnostic raw-text subword tokenizer supporting BPE and Unigram.
- **`[Established]`** Karpathy, A. *minbpe* (Reference Implementation). [github.com/karpathy/minbpe](https://github.com/karpathy/minbpe) — Minimalist, clean reference demonstrating byte-level BPE from scratch.

## 4. Embedding Systems
- **`[Established]`** Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space* (`Word2Vec`). [arXiv:1301.3781](https://arxiv.org/abs/1301.3781) — Demonstrated dense continuous vector representations capturing syntactic/semantic relationships.
- **`[Established]`** Press, O., & Wolf, L. (2017). *Using the Output Embedding to Improve Language Models*. [arXiv:1608.05859](https://arxiv.org/abs/1608.05859) — Proved weight-tying input embeddings and output softmax projections reduces parameters and improves perplexity.
- **`[Established]`** Karpukhin, V., et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering* (`DPR`). [arXiv:2004.04906](https://arxiv.org/abs/2004.04906) — Dual-encoder dense embedding retrieval outperforming pure lexical matching.

## 5. Transformer Architecture
- **`[Established]`** Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) — Introduced the Transformer self-attention architecture.
- **`[Established]`** Zhang, B., & Sennrich, R. (2019). *Root Mean Square Layer Normalization* (`RMSNorm`). [arXiv:1910.07467](https://arxiv.org/abs/1910.07467) — Simplified normalization removing mean-centering for faster, stable training.
- **`[Established]`** Shazeer, N. (2020). *GLU Variants Improve Transformer* (`SwiGLU`). [arXiv:2002.05202](https://arxiv.org/abs/2002.05202) — Showed gated linear units such as SwiGLU outperform standard ReLU/GELU FFNs.
- **`[Established]`** Su, J., Lu, Y., Pan, S., Ahmed, M., & Liu, Y. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding* (`RoPE`). [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) — Encodes relative token distance via rotation matrices in Q/K attention spaces.
- **`[Established]`** Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. [arXiv:2205.14135](https://arxiv.org/abs/2205.14135) — Exact tiled attention avoiding quadratic HBM memory reads/writes on GPU.
- **`[Established]`** Ainslie, J., Lee-Thorp, J., de Jong, M., et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. [arXiv:2305.13245](https://arxiv.org/abs/2305.13245) — Grouped-Query Attention slashing KV-cache footprint during inference.

## 6. Alternative & Experimental Neural Architectures
- **`[Experimental / Active Research]`** Peng, B., et al. (2023). *RWKV: Reinventing RNNs for the Era of Efficient LLMs*. [arXiv:2305.13048](https://arxiv.org/abs/2305.13048) — Linear-attention RNN enabling parallel training with $O(1)$ per-token inference.
- **`[Experimental / Active Research]`** Sun, Y., Dong, L., Huang, S., et al. (2023). *Retentive Network: A Successor to Transformer for Large Language Models* (`RetNet`). [arXiv:2307.08621](https://arxiv.org/abs/2307.08621) — Dual parallel/recurrent/chunkwise retention formulation.
- **`[Experimental / Active Research]`** Gu, A., & Dao, T. (2023). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. [arXiv:2312.00752](https://arxiv.org/abs/2312.00752) — Input-selective state space models scaling linearly with sequence length.
- **`[Experimental / Active Research]`** Beck, M., Pöppel, K., Hochreiter, S., et al. (2024). *xLSTM: Extended Long Short-Term Memory*. [arXiv:2405.04517](https://arxiv.org/abs/2405.04517) — Exponential gating and matrix memory revitalizing LSTM architectures.
- **`[Experimental / Active Research]`** Behrouz, A., Zhong, P., & Mirrokni, V. (2024). *Titans: Learning to Memorize at Test Time*. [arXiv:2501.00663](https://arxiv.org/abs/2501.00663) — Hybrid short-term attention plus test-time neural long-term memory module updated by surprise.

## 7. Language Model Pretraining & Scaling Laws
- **`[Established]`** Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language Models are Unsupervised Multitask Learners* (`GPT-2`). [OpenAI PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — Demonstrated general zero-shot language patterns emerging from autoregressive next-token pretraining.
- **`[Established]`** Kaplan, J., et al. (2020). *Scaling Laws for Neural Language Models*. [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) — Characterized power-law loss scaling across compute, dataset size, and parameter count.
- **`[Established]`** Hoffmann, J., Borgeaud, S., Mensch, A., et al. (2022). *Training Compute-Optimal Large Language Models* (`Chinchilla`). [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) — Established roughly equal scaling (~20 tokens per parameter) for compute-optimal pretraining.
- **`[Established]`** Eldan, R., & Li, Y. (2023). *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* [arXiv:2305.07759](https://arxiv.org/abs/2305.07759) — Proved models under 10M parameters can generate fluent, coherent stories on focused, simple curricula.

## 8. Supervised Fine-Tuning (SFT) & Parameter-Efficient Tuning
- **`[Established]`** Hu, E. J., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) — Freezes base weights and learns compact rank-decomposed adaptation matrices.
- **`[Established]`** Ouyang, L., et al. (2022). *Training language models to follow instructions with human feedback* (`InstructGPT`). [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) — Standardized SFT + human preference alignment pipeline.

## 9. Human Feedback & Preference Learning
- **`[Established]`** Christiano, P. F., Leike, J., Brown, T., Martic, M., Legg, S., & Amodei, D. (2017). *Deep reinforcement learning from human preferences*. [arXiv:1706.03741](https://arxiv.org/abs/1706.03741) — Foundational preference-comparison reward learning framework.
- **`[Established]`** Rafailov, R., Sharma, A., Mitchell, E., Manning, C. D., Ermon, S., & Finn, C. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (`DPO`). [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) — Optimizes preference alignment directly via binary cross-entropy without unstable PPO reinforcement loops.

## 10. Memory & Retrieval Systems
- **`[Established]`** Graves, A., Wayne, G., & Danihelka, I. (2014). *Neural Turing Machines*. [arXiv:1410.5401](https://arxiv.org/abs/1410.5401) — Coupled neural controllers with differentiable external memory arrays.
- **`[Established]`** Malkov, Y. A., & Yashunin, D. A. (2018/2020). *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs* (`HNSW`). [arXiv:1603.09320](https://arxiv.org/abs/1603.09320) — Fast graph-based vector similarity index underlying modern memory search.
- **`[Established]`** Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (`RAG`). [arXiv:2005.11401](https://arxiv.org/abs/2005.11401) — Integrates parametric language weights with non-parametric retrieved documents.
- **`[Experimental / Active Research]`** Packer, C., et al. (2023). *MemGPT: Towards LLMs as Operating Systems*. [arXiv:2310.08560](https://arxiv.org/abs/2310.08560) — OS-inspired virtual context paging between working context and persistent archival storage.

## 11. Continual Learning
- **`[Established]`** Rolnick, D., Ahuja, A., Schwarz, J., Lillicrap, T., & Wayne, G. (2019). *Experience Replay for Continual Learning* (`CLEAR`). [arXiv:1811.11682](https://arxiv.org/abs/1811.11682) — Demonstrated stability via rehearsing stored episodic replay buffers alongside new learning.
- **`[Established]`** Shin, H., Lee, J. K., Kim, J., & Kim, J. (2017). *Continual Learning with Deep Generative Replay*. [arXiv:1705.08690](https://arxiv.org/abs/1705.08690) — Dual generator-solver architecture for pseudo-rehearsal without storing raw past inputs.

## 12. Catastrophic Forgetting
- **`[Established]`** Kirkpatrick, J., et al. (2017). *Overcoming catastrophic forgetting in neural networks* (`EWC`). [arXiv:1612.00796](https://arxiv.org/abs/1612.00796) — Quantified synaptic importance via Fisher information to penalize overwriting prior task knowledge.

## 13. Training Monitoring & Visualization
- **`[Established]`** Vig, J. (2019). *A Multiscale Visualization of Attention in the Transformer Model* (`BertViz`). [arXiv:1906.05714](https://arxiv.org/abs/1906.05714) — Interactive multi-scale visualization of attention weights across heads and layers.
- **`[Established]`** Elhage, N., Nanda, N., Olah, C., et al. (2021). *A Mathematical Framework for Transformer Circuits*. [transformer-circuits.pub](https://transformer-circuits.pub/2021/framework/index.html) — Mechanistic interpretability lens explaining residual streams, attention circuits, and induction heads.
- **`[Established]`** PyTorch TensorBoard Integration (`torch.utils.tensorboard`). [pytorch.org/docs/stable/tensorboard.html](https://pytorch.org/docs/stable/tensorboard.html) — Standard scalar, histogram, and graph telemetry logging reference.

## 14. Model Evaluation & Testing
- **`[Established]`** Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2016). *Pointer Sentinel Mixture Models* (introduced `WikiText-2` / `WikiText-103` language modeling benchmarks). [arXiv:1609.07843](https://arxiv.org/abs/1609.07843) — Clean perplexity benchmarks for evaluating language modeling generalization.
- **`[Established]`** EleutherAI. *Language Model Evaluation Harness* (`lm-evaluation-harness`). [github.com/EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) — Standardized reproducible evaluation suite for held-out tasks and zero/few-shot benchmarks.

## 15. Open-Source Licensing & Dataset Governance
- **`[Established]`** Apache Software Foundation (2004). *Apache License, Version 2.0*. [apache.org/licenses/LICENSE-2.0](http://www.apache.org/licenses/LICENSE-2.0) — Permissive open-source software and patent-grant license adopted by Project Genesis.
- **`[Established]`** Gebru, T., et al. (2018). *Datasheets for Datasets*. [arXiv:1803.09010](https://arxiv.org/abs/1803.09010) — Structured provenance, bias, and lifecycle documentation standard for training datasets.
- **`[Established]`** Mitchell, M., et al. (2019). *Model Cards for Model Reporting*. [arXiv:1810.03993](https://arxiv.org/abs/1810.03993) — Standardized reporting of model intended uses, evaluation scores, and limitations.
- **`[Established]`** Soldaini, L., Kinney, R., Bhagia, A., et al. (2024). *Dolma: an Open Corpus of Three Trillion Tokens for Language Model Pretraining Research*. [arXiv:2402.00159](https://arxiv.org/abs/2402.00159) — Transparent open-source dataset curation, filtering, and deduplication pipeline.
- **`[Established]`** Penedo, G., et al. (2024). *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale*. [arXiv:2406.17557](https://arxiv.org/abs/2406.17557) — Empirical ablations proving rigorous filtering and deduplication dramatically boost pretraining quality.
