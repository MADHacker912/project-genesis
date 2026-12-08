# Dataset Governance, Provenance & Open-Source Hygiene

**Goal:** Ensure every byte of text that shapes Project Genesis is legally permissible, privacy-safe, cleanly documented, deduplicated, and free from benchmark contamination.

---

## 1. Core Data Principles

"Garbage in, garbage out." Research such as *TinyStories* (Eldan & Li, 2023) and *FineWeb* (Penedo et al., 2024) demonstrates that small models trained on clean, well-curated data consistently outperform larger models trained on noisy text.

Project Genesis enforces five mandatory rules for all datasets:
1. **Provenance Before Ingestion:** No dataset enters `data/raw/` without an accompanying Dataset Datasheet entry recording source URL, version/snapshot, and license.
2. **License Compatibility:** Only ingest data whose license permits our open-source Apache 2.0 research/training workflow (e.g., Public Domain, CC0, CC-BY, MIT, Apache 2.0, or explicitly verified open ML corpora). Never redistribute proprietary or unlicensed scraped data inside Git.
3. **Zero Private Data in Version Control:** Personal logs, private chats, emails, API keys, and user memory databases stay strictly out of Git (`.gitignore` protects `data/raw/*`, `data/processed/*`, `data/private/`, `memory_store/`, `*.sqlite`, `*.db`).
4. **Train / Validation / Test Isolation:** Evaluation benchmarks and held-out validation splits must be split and hash-deduplicated *before* tokenization or training so we never fool ourselves with memorized test prompts.
5. **No Hidden Pretrained Distillation Reliance Without Disclosure:** Note carefully—some public datasets (such as *TinyStories*, generated using GPT-3.5/4) are synthetic corpora created by external LLMs. Project Genesis's non-negotiable rule prohibits external LLMs in our *runtime engine* and pretrained *model weights*, while dataset choices must still be explicitly labeled as `human-authored`, `synthetic`, or `mixed` in our provenance sheets so developmental claims remain completely transparent. (Prioritize human-authored open texts such as public-domain books, open encyclopedic/educational text, and hand-authored deterministic curricula whenever purity of developmental observation is studied!)

---

## 2. Candidate Open Datasets by Phase

*(Note: No datasets have been downloaded in Phase 0; this table guides Phase 2–3 selection after license verification.)*

| Phase | Purpose | Candidate Sources (Verify License Snapshot at Download) | Expected Scale |
| --- | --- | --- | --- |
| **Phase 1** | Toy pattern & bigram verification | Synthetic deterministic generators written in repo (`XOR`, arithmetic patterns, tiny wordlists) | `< 1 MB` |
| **Phase 2** | Tiny BPE & Transformer CPU sanity checks | Public-domain literature (Project Gutenberg curated clean subset) or small synthetic grammar corpora | `1 MB – 50 MB` |
| **Phase 3** | Coherent English pretraining (External GPU) | Clean open-web educational subsets (e.g., FineWeb-Edu / Dolma filtered subsets) and/or TinyStories (explicitly labeled synthetic if used) | `200 MB – 10 GB` |
| **Phase 5–6** | Instruction SFT & Reasoning | Hand-authored Project Genesis tasks + verified permissive open instruction corpora (CC-BY / Apache / MIT only) | `10 MB – 500 MB` |
| **Phase 8** | Continual Learning & Anchor Replay | Verified human corrections + sampled anchor subsets from Phase 3/6 clean splits | `1 MB – 100 MB` |

---

## 3. Data Processing Pipeline Standards

Before raw text becomes tokenized training shards in `data/processed/`:
1. **Encoding Normalization:** Validate UTF-8, normalize line endings, strip corrupt control characters.
2. **Exact & Fuzzy Deduplication:** Hash documents (`SHA-256`) to drop exact copies; apply MinHash/substring deduplication on larger corpora to prevent overfitting repeated boilerplate.
3. **PII & Secret Scrubbing:** Strip email addresses, phone numbers, API key patterns, and local filesystem paths—especially critical before moving any interactive experience into continual-learning replay buffers.
4. **Contamination Check:** Cross-check held-out validation/eval prompts against training shards to guarantee zero overlap.
5. **Deterministic Sharding & Hashing:** Record SHA-256 checksums of final `.bin` token shards inside experiment manifests.

---

## 4. Mandatory Dataset Datasheet Template (Based on Gebru et al., 2018)

Every dataset added to Project Genesis in Phase 2+ must have a completed card saved under `docs/datasets/<dataset_name>.md`:

```markdown
# Dataset Card: <Name>

- **Version / Snapshot Date:** YYYY-MM-DD
- **Source URL:** <canonical link>
- **License:** <SPDX identifier or exact license terms>
- **Authorship Type:** [Human-Authored | Synthetic | Mixed]
- **Motivation & Intended Phase:** <e.g., Phase 3 Pretraining>
- **Size:** <raw bytes / document count / token count>
- **Preprocessing Applied:** <normalization, deduplication, PII filters>
- **Split Policy & Contamination Check:** <train/val/test split hashes>
- **Known Limitations & Biases:** <domain skew, language coverage, artifacts>
- **Local Storage Path (Gitignored):** `data/raw/<name>/`
- **Processed Shard SHA-256:** `<hash>`
```
