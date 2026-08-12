# Custom model training: implementation and reproducibility overview

This document explains what the code in [`custom-models-training`](../custom-models-training/) does, how the custom models were trained, what was recorded, and which implementation details matter when interpreting or reproducing the runs.

The review is based on the repository at commit `9b7528b` (`main`), including the training code, its Git history, the custom-model analysis notebooks, and the committed Weights & Biases (W&B) loss export. The repository README explicitly says that this is a cleanup of the experimental repository and that exact reproduction may differ. Accordingly, this document separates:

- what the current script is configured to do;
- what the committed artifacts show was actually run; and
- what cannot be recovered from the repository alone.

## 1. Short version

The project trained randomly initialized BERT architectures as language models to study how self-attention geometry changes during training.

The recorded experiment set contains 24 runs:

- two sizes: BERT-mini (`bert_small`) and BERT-base (`bert`);
- two attention modes: bidirectional encoder and causal decoder;
- three text datasets: Jigsaw comments, English Wikipedia, and English RedPajama;
- two initializations: ordinary initialization and a special initialization in which every attention query weight matrix starts equal to its key weight matrix.

Every recorded run reached 200,000 optimizer steps. The current script also supports BERT-large, but no corresponding large-model training curves or custom-checkpoint score files are committed.

All models use the BERT uncased WordPiece tokenizer. The model configurations are downloaded from Hugging Face, but pretrained model weights are **not** loaded. Training uses a 15% masking collator, a learning rate of `5e-5`, 200 warmup steps, weight decay `0.01`, mixed precision, checkpointing every 1,000 steps, and W&B logging every 200 steps. There is no validation loop or downstream classification training.

Several details are easy to miss:

1. Jigsaw's toxicity labels are prepared but are overwritten by the language-modeling collator. Jigsaw is used as a source of text, not as a supervised toxicity task.
2. The decoder uses a causal BERT language-model head, but it is still fed by the masked-language-modeling collator. This is a sparse, noise-injected causal objective rather than the usual full next-token objective.
3. The Wikipedia and RedPajama mapping code inserts spaces between the characters of each string before tokenization. This appears unintended but is the behavior written in the code.
4. “Symmetric initialization” means query and key **weights** are equal only at step zero. They are separate parameters and can diverge immediately.
5. The current distributed barriers make the README's direct `python train.py ...` command unreliable as written, and the Wikipedia path reaches a barrier before the script initializes distributed training.

## 2. File-by-file map

| File | Role |
|---|---|
| [`train.py`](../custom-models-training/train.py) | Main entry point. Selects data and model, tokenizes data, configures Hugging Face `Trainer`, launches training, saves checkpoints, and attaches the symmetry callback. |
| [`prepare_jigsaw.py`](../custom-models-training/prepare_jigsaw.py) | Reads the nested Kaggle Jigsaw ZIP files and writes gzipped JSON train/test datasets. |
| [`dataset.py`](../custom-models-training/dataset.py) | Defines the serializable `Sample`, `TrainDataset`, `TestDataset`, and scored-dataset containers. |
| [`custom_attention.py`](../custom-models-training/custom_attention.py) | Defines the BERT self-attention layer used for query/key-equal initialization. |
| [`symmetry_utils.py`](../custom-models-training/symmetry_utils.py) | Builds per-head query/key products and computes symmetric/asymmetric energy fractions. |
| [`wandb_callback.py`](../custom-models-training/wandb_callback.py) | Calculates and logs per-layer, per-head attention geometry during training. |
| [`test_dist.py`](../custom-models-training/test_dist.py) | Small diagnostic for checking availability and behavior of Gloo, NCCL, or MPI process groups. It is not called by training. |
| [`requirements.txt`](../custom-models-training/requirements.txt) | Pinned environment used by this training folder. |

Related files outside the folder provide evidence about the completed runs:

- [`symmetric-initialization-data.csv`](../_data/custom-models/symmetric-initialization-data.csv) is a W&B export containing losses at every 200 steps for the 24 recorded runs.
- [`symmetric-initialization-loss.csv`](../_data/custom-models/symmetric-initialization-loss.csv) is a reduced table used by the symmetric-initialization analysis notebook.
- [`notebooks-scores/custom-models`](../notebooks-scores/custom-models/) contains the notebooks that load saved checkpoints and compute post-training symmetry and directionality scores.
- [`_results/custom-models`](../_results/custom-models/) contains the resulting score dictionaries for the 12 ordinary-initialization small/base runs.

## 3. End-to-end training flow

At a high level, one invocation follows this path:

```text
CLI arguments and environment variables
                |
                v
      Select one training dataset
      /            |             \
 Jigsaw JSON    Wikipedia     RedPajama stream
      \            |             /
                v
       Tokenize with BERT uncased
                |
                v
 Download a BERT configuration, then create
 a new model with random weights
                |
       +--------+---------+
       |                  |
 bidirectional        causal decoder
 BertForMaskedLM      BertLMHeadModel
       |                  |
       +--------+---------+
                |
 optional: replace every self-attention module
 and start query.weight == key.weight
                |
                v
  Dynamic 15% token masking in each batch
                |
                v
 Hugging Face Trainer for 200,000 optimizer steps
                |
       +--------+---------+
       |                  |
 checkpoints/W&B      final model/tokenizer
       |                  |
       v                  v
 later notebooks compute layer-level geometry
```

`main()` selects exactly one dataset and calls `train_from_scratch()` once. The local-data branch technically loops over all `*.json.gz` files, but it accepts only the exact file name `jigsaw.json.gz`; every other gzipped JSON file is ignored.

## 4. Models

### 4.1 Available sizes

The model architecture is selected with `--model_name`.

| CLI name | Configuration source | Layers | Hidden width | Heads | Head width | Feed-forward width | Approx. parameters |
|---|---|---:|---:|---:|---:|---:|---:|
| `bert_small` | `prajjwal1/bert-mini` | 4 | 256 | 4 | 64 | 1,024 | 11.2M |
| `bert` | `google-bert/bert-base-uncased` | 12 | 768 | 12 | 64 | 3,072 | 109.5M |
| `bert_large` | `google-bert/bert-large-uncased` | 24 | 1,024 | 16 | 64 | 4,096 | 335.2M |

The parameter counts are the approximate unique parameter counts for the corresponding BERT language-model head with tied input/output token embeddings. The symmetric-initialization variant has the same number of parameters.

All three configurations use a 512-position BERT input format and the uncased BERT vocabulary. `bert_small` deliberately combines the BERT-mini architecture with the `google-bert/bert-base-uncased` tokenizer. BERT-mini was built for the same vocabulary, so the sizes are compatible.

The repository does not pin a Hugging Face model revision. A fresh run therefore downloads whichever revision of each configuration/tokenizer is current or cached in the environment.

### 4.2 These are trained from scratch

The script calls `AutoConfig.from_pretrained(...)`, but it never calls `from_pretrained(...)` for the language model itself. Instead it constructs one of these classes directly from the configuration:

```python
model = BertForMaskedLM(config)
# or
model = BertLMHeadModel(config)
```

This distinction is important:

- the architecture settings and tokenizer come from pretrained-model repositories;
- the transformer, embeddings, and language-model head begin with newly initialized weights;
- the training is pretraining-style language modeling, not fine-tuning an existing BERT checkpoint.

### 4.3 Encoder mode

`--mode encoder` builds `BertForMaskedLM` with ordinary bidirectional BERT attention. Each token can attend to valid tokens on both its left and right.

The 15% masking collator selects target positions, corrupts their input tokens, and asks the model to reconstruct the original tokens. Under the pinned Transformers version, the standard corruption rule is approximately:

- 80% of selected tokens become `[MASK]`;
- 10% become a random vocabulary token;
- 10% remain unchanged;
- all unselected and padding positions are excluded from the loss.

Mask choices are made when a batch is collated. If an example is encountered repeatedly, it can receive a different mask pattern on different passes.

There is no next-sentence-prediction loss.

### 4.4 Decoder mode

`--mode decoder` first sets `config.is_decoder = True`, then builds `BertLMHeadModel`. BERT's attention mask becomes causal: position `t` cannot use future positions.

The data collator, however, is unchanged and still performs 15% masked-language-model corruption. `BertLMHeadModel` applies its causal-language-model loss with shifted predictions, while the collator supplies labels only at the selected positions. The practical objective is therefore:

- predict the next token causally;
- compute loss at only roughly 15% of token positions;
- inject `[MASK]`/random/unchanged corruption into the sequence, which can affect predictions of later tokens.

This is **not** the usual decoder-only setup, where every non-padding token is an uncorrupted next-token target. It may be intentional to keep the input corruption comparable across encoder and decoder experiments, but the code does not explain the choice.

The decoder remains a BERT architecture with BERT token, position, and segment embeddings. It is not converted into GPT.

## 5. Symmetric initialization

The optional `--init symmetric-init` path replaces every `BertSelfAttention` module with `BertSelfAttentionSymmetricInit`.

For each attention layer, the custom constructor creates new query, key, and value projections and then performs:

```python
self.query.weight = nn.Parameter(self.key.weight.detach().clone())
```

For a head with query and key projections `Q` and `K`, the repository studies the bilinear matrix

```text
M = Q^T K
```

At initialization, `Q = K`, so:

```text
M = Q^T Q
```

which is symmetric and positive semidefinite. This gives the experiment a known, maximally symmetric starting point.

Important qualifications:

- The clone creates two distinct trainable parameters. Query and key weights are not tied, and no constraint or regularizer keeps them equal after the first update.
- Only the weights are copied. Query and key biases are separately initialized and are not made equal.
- The attention output projection is not changed.
- The whole self-attention block is created **after** the enclosing BERT model has applied BERT's normal initialization. Its query, key, and value `nn.Linear` modules therefore retain PyTorch's default linear initialization rather than the ordinary run's BERT normal initialization. The query weight is then replaced by a clone of the key weight. Thus the comparison changes more than symmetry alone: the distribution of all three input projections, and their biases, also differs from an ordinary run.
- “Symmetric” refers to the weight-product geometry, not necessarily to complete attention logits after biases, positional effects, masking, and softmax.

## 6. Datasets and preprocessing

### 6.1 Jigsaw Toxic Comment Classification Challenge

Jigsaw is the only dataset prepared locally. `prepare_jigsaw.py` expects this structure:

```text
<raw>/jigsaw/jigsaw-toxic-comment-classification-challenge.zip
```

That archive must contain the competition's nested `train.csv.zip`, `test.csv.zip`, and `test_labels.csv.zip` files.

The preparation script collapses the six original toxicity fields into one Boolean:

- `toxic`
- `severe_toxic`
- `obscene`
- `threat`
- `insult`
- `identity_hate`

A sample is positive if any field is `1`. Test rows with any `-1` label are excluded. The script writes:

```text
<train>/jigsaw.json.gz
<test>/jigsaw.json.gz
```

Each stored record has an ID, comment text, and Boolean label. No development split is created.

The `--train` and `--test` output directories must already exist; the preparation script opens files inside them but does not create the directories.

During training, all Jigsaw training comments are tokenized in a single tokenizer call with truncation and padding enabled. This has several consequences:

- every comment is truncated to the tokenizer's model limit, normally 512 tokens;
- all comments are padded to the longest retained sequence in the full training set, not merely the longest sequence in a minibatch;
- the full tokenized dataset is materialized as PyTorch tensors in memory;
- the stored toxicity label is initially attached as `labels`, but `DataCollatorForLanguageModeling` replaces that field with token-level language-model labels.

The toxicity class is therefore not learned. The comments simply provide a smaller, domain-specific text corpus. The prepared Jigsaw test set and the `dev_samples` field are never passed to `Trainer`.

### 6.2 English Wikipedia

`--train wiki` loads:

```python
load_dataset("wikipedia", "20220301.en", num_proc=8)
```

Only its `train` split is used. Tokenization maps over the dataset using eight processes, pads every item to exactly 512 positions, and saves the result under:

```text
${TMP_PATH}/tokenized_wikipedia
```

The cache is reused on later runs.

There is no document chunking. One dataset row becomes one 512-position sequence, and text after the first retained sequence is discarded.

The mapping expression is:

```python
[" ".join(x) for x in x["text"]]
```

In a batched Hugging Face dataset map, each element of `x["text"]` is normally a string. Calling `" ".join(...)` on that string inserts spaces between its characters. For example, `"Hello"` becomes `"H e l l o"` before WordPiece tokenization. This materially changes the corpus and is almost certainly not the intended equivalent of passing `x["text"]` directly.

### 6.3 RedPajama V2

`--train red_pajama` loads a streaming dataset:

```python
load_dataset(
    "togethercomputer/RedPajama-Data-V2",
    name="default",
    languages=["en"],
    snapshots=["2023-14"],
    streaming=True,
)
```

The `train` iterable is tokenized lazily from `raw_content`, with truncation and padding to exactly 512 positions. It is not saved to the local tokenized-data cache.

The same character-spacing expression is used:

```python
[" ".join(x) for x in x["raw_content"]]
```

If `raw_content` contains strings as expected, spaces are inserted between characters here as well.

Because this is an iterable/streaming dataset, a fixed `max_steps` is necessary: the trainer cannot derive a normal epoch length. When a RedPajama run resumes, `ignore_data_skip=True` tells `Trainer` not to advance through the stream to reconstruct the exact pre-checkpoint data position. Resume is faster, but earlier stream examples can be seen again.

### 6.4 Common tokenization behavior

All datasets use the uncased BERT tokenizer, which adds BERT special tokens and returns `input_ids`, `attention_mask`, and normally `token_type_ids`.

The code does not concatenate short documents and repack them into full sequences. Padding therefore contributes computation but is masked out of attention and loss. Wikipedia and RedPajama are explicitly padded to 512. Jigsaw is padded once to the longest retained Jigsaw sequence.

The mapped Wikipedia cache is named only by dataset (`tokenized_wikipedia`). It does not encode tokenizer name, tokenizer revision, maximum length, or preprocessing-code version, so stale or incompatible cached tokenization can be reused silently.

## 7. Training configuration

### 7.1 Explicit settings

| Setting | Value in current script | Meaning |
|---|---:|---|
| Optimizer steps | `200_000` | Fixed training length; this overrides epoch-based training. |
| Per-device training batch | CLI, default `32` | Number of sequences in one forward/backward microbatch on each process/device. |
| Gradient accumulation | CLI, default `8` | Eight microbatches are accumulated before one optimizer update. |
| Per-device evaluation batch | same as training batch | Configured but unused because there is no evaluation dataset. |
| Learning rate | `5e-5` | Peak learning rate after warmup. |
| Warmup | `200` optimizer steps | 0.1% of the 200,000-step schedule. |
| Weight decay | `0.01` | Applied by the trainer to decay-eligible parameters. |
| Masking probability | `0.15` | Fraction of token positions selected by the collator. |
| Mixed precision | `fp16=True` | Uses 16-bit floating-point training where supported. |
| Log interval | every `200` optimizer steps | Produces 1,000 scheduled log points over a complete run. |
| Save interval | every `1_000` optimizer steps | Produces 200 scheduled checkpoint events. |
| Retained checkpoints | `save_total_limit=1` | The current script keeps only the newest periodic checkpoint in a run directory. |
| Evaluation | `evaluation_strategy="no"` | No validation loss or metrics. |
| DDP backend | `gloo` | Distributed communication backend requested through `TrainingArguments`. |
| DDP timeout | `60` seconds | Short timeout for distributed startup/operations. |
| Initial explicit seed | `transformers.set_seed(0)` | Controls model construction and other RNGs at startup. |

The effective global batch size in sequences per optimizer update is:

```text
device batch size x gradient accumulation steps x number of processes
```

With defaults, this is:

```text
32 x 8 x world_size = 256 x world_size sequences/update
```

For one process, a complete 200,000-step run presents 51.2 million sequence instances to the model. For 512-position inputs, that is at most 26.2 billion padded token positions. Both figures scale with `world_size`; actual non-padding tokens are lower, and finite datasets are revisited many times.

The Git history shows an intermediate continuation setup with batch `128` and accumulation `2`, which preserves the same 256 sequences per single-process optimizer step. The current CLI makes these values configurable. The repository does not record the process count used for each committed run, so the exact global batch size and total corpus exposure cannot be recovered.

### 7.2 Trainer defaults that also affect training

The script leaves several choices to Hugging Face `Trainer`. Under the folder's pinned Transformers `4.39.1`, the relevant defaults include:

- AdamW implemented by PyTorch;
- Adam betas `0.9` and `0.999`, epsilon `1e-8`;
- a linear learning-rate schedule, rising during warmup and then decaying toward zero;
- maximum gradient norm `1.0`;
- no dataloader drop-last;
- automatic removal of dataset columns that the model does not accept;
- training-argument seed `42` unless overridden.

The explicit `transformers.set_seed(0)` happens before model construction, so it determines the initial ordinary model weights. `TrainingArguments` does not set `seed=0`; `Trainer` can subsequently apply its default seed for sampler/data-loader behavior. The run therefore does not consistently use one documented seed for every random component.

Dropout and other architectural defaults come from the downloaded BERT configurations, normally `0.1` for hidden and attention-probability dropout.

### 7.3 No evaluation or model selection

There is no `eval_dataset`, no evaluation strategy, no early stopping, and no best-checkpoint selection. Training always targets 200,000 optimizer steps unless interrupted.

The losses in the committed CSV are training losses logged over training intervals. They are not held-out losses and should not be read as generalization measurements. Cross-entropy values from encoder and decoder runs are also not directly equivalent because the models use different attention masks and loss alignment.

## 8. Distributed execution and environment

### 8.1 Required environment variables

`train.py` loads `.env` and then requires these values before parsing CLI arguments:

| Variable | Use |
|---|---|
| `HF_TOKEN` | Passed to `huggingface_hub.login()` for dataset/config/tokenizer access. |
| `TMP_PATH` | Root for W&B files, Hugging Face dataset cache, and tokenized Wikipedia. |
| `WANDB_RUN_ID` | Used as the final component of run-specific output paths and picked up by W&B. |
| `WANDB_PROJECT` | W&B project used by the Trainer integration. |
| `WANDB_API_KEY` | Not asserted directly, but normally needed by `wandb.login()`. |

The script also sets:

```text
WANDB_LOG_MODEL=end
WANDB_DIR=${TMP_PATH}
HF_DATASETS_CACHE=${TMP_PATH}/.cache/huggingface/datasets
```

The README's sample `.env` mentions only `HF_TOKEN` and `WANDB_API_KEY`. A run using the current file will stop at import time unless `TMP_PATH`, `WANDB_RUN_ID`, and `WANDB_PROJECT` are supplied too. `WANDB_RUN_ID` is asserted twice; that duplication has no additional effect.

### 8.2 Process/rank handling

The script reads `RANK`, `LOCAL_RANK`, and `WORLD_SIZE` from the environment. Only global `rank` is used for rank-zero-only directory creation, model printing, final saves, and `wandb.finish()`. The parsed `--local-rank` value and the `local_rank`/`world_size` Python variables are otherwise unused.

The code relies on Hugging Face/Accelerate to initialize distributed training through `TrainingArguments`, then calls `torch.distributed.barrier()` directly.

There are two reproducibility/runtime issues:

1. A normal one-process invocation may not have an initialized process group, so the unconditional barrier immediately before training can raise “Default process group has not been initialized.” This conflicts with the README's direct `python train.py ...` example.
2. The non-streaming Wikipedia path calls a barrier **before** `TrainingArguments` is constructed. Even a normal `torchrun` launch only supplies rank environment variables; it does not by itself execute `init_process_group()` inside this script before that early barrier. Wikipedia therefore needs an externally initialized process group or a code fix.

`test_dist.py` explicitly initializes a process group and can help diagnose a cluster backend, but `train.py` does not import or invoke it.

The requested DDP backend is Gloo. Gloo can communicate CPU tensors and can be used in some GPU setups, but NCCL is normally the optimized CUDA backend. `fp16=True` also requires compatible hardware and software; it is not a portable CPU setting.

### 8.3 Dependency definitions disagree

The folder-specific requirements pin the training stack to:

```text
torch 2.2.1
transformers 4.39.1
datasets 2.18.0
accelerate 0.34.2
wandb 0.18.1
```

The root [`environment.yaml`](../environment.yaml) instead specifies Python 3.12.3, PyTorch 2.5.1, Transformers 4.48.0, Datasets 2.19.1, and Accelerate 1.2.1, and it does not list W&B or `python-dotenv`. The root README also says the scripts were tested with PyTorch 2.5.1. For the exact APIs used in this folder, `custom-models-training/requirements.txt` is the more internally complete environment, but neither environment file proves which package build produced the committed runs.

## 9. Checkpointing, resume, and outputs

For one run, names are built as follows:

```text
run name:
  <model>--<mode>--<dataset>[--symmetric-init]

checkpoint root:
  <model-save>/<model>-<mode>-<dataset>[--symmetric-init]/
    training_output/<WANDB_RUN_ID>/

created log directory:
  <model-save>/<model>-<mode>-<dataset>[--symmetric-init]/
    training_logs/<WANDB_RUN_ID>/
```

The `training_logs` directory is created, but `logging_dir` is commented out, so the script never explicitly points Trainer at that directory.

The current code saves every 1,000 steps and keeps only one periodic checkpoint. The original training-code commit used `save_total_limit=201`, enough to retain all 200 scheduled step checkpoints from 1,000 through 200,000. This historical setting explains why the analysis notebooks iterate over many `checkpoint-*` directories even though the cleanup script now keeps only one.

`--checkpoint <path>` passes the path directly to `trainer.train(resume_from_checkpoint=...)`. A normal Trainer checkpoint can restore model, optimizer, scheduler, scaler, RNG, and trainer state. For RedPajama, `ignore_data_skip=True` deliberately relaxes exact data-position restoration as described earlier.

At the end, rank zero executes:

```python
trainer.save_model(output_dir=str(model_dir))
tokenizer.save_pretrained(save_directory=str(model_dir))
```

This final save goes to the top-level `--model-save` directory, not to the run-specific directory. If the same `--model-save` path is reused for multiple variants, later runs can overwrite the previous final model/config/tokenizer. Periodic checkpoints remain under the variant/run-ID path.

`WANDB_LOG_MODEL=end` asks the Hugging Face W&B integration to log the model at the end of training.

## 10. Geometry logged during training

`WandbSymmetryCallback` runs on each Trainer logging event, scheduled every 200 optimizer steps.

`report_to="wandb"` also makes Trainer install its ordinary W&B integration for training loss and Trainer state. The custom callback is a second `WandbCallback` subclass. Its `on_log()` method calls the parent callback's `on_evaluate()` hook, rather than its `on_log()` hook, and then sends the geometry dictionary with `wandb.log()` directly. In practice, the standard callback handles ordinary Trainer logs while the custom callback adds geometry metrics to the same W&B run.

### 10.1 Query/key geometry

For every layer and head, the callback reshapes query and key weights into head-specific projections and computes:

```text
M = Q^T K
```

It logs:

- symmetry fraction for each head;
- Frobenius norm of `M` for each head;
- mean, minimum, maximum, median, and variance of symmetry over all heads/layers.

The symmetry score is equivalent to:

```text
|| (M + M^T) / 2 ||_F^2
-------------------------
          || M ||_F^2
```

A score near `1` means the product is almost entirely symmetric. A score near `0` means it is almost entirely skew-symmetric. The utility also calculates the complementary asymmetric fraction, but the callback discards it and logs only symmetry.

### 10.2 Value/output geometry

The callback pairs each attention value projection with the following BERT self-output dense projection and calculates analogous `WvWo` metrics. It logs both `WqWk` and `WvWo` statistics under layer/head-specific W&B keys.

If a model exposes a `loss_stats` attribute, those values are added as well, although the BERT models created here do not define that attribute.

The callback calls `wandb.log()` directly without an explicit rank-zero guard. Trainer callbacks normally execute in each process, so distributed runs depend on W&B/Trainer behavior to avoid duplicate or conflicting logging.

At each logging event, the callback emits four per-head values—symmetry and norm for `WqWk`, plus symmetry and norm for `WvWo`—and ten aggregate symmetry values (five for each product type). That is about 74 custom scalars for BERT-mini, 586 for BERT-base, and 1,546 for BERT-large every 200 steps. Computing and transferring these metrics adds nontrivial logging overhead, especially for the large model.

## 11. Post-training checkpoint analysis

The score notebooks in `notebooks-scores/custom-models` expect directories such as:

```text
_data/custom-models/bert-encoder-wikipedia/training_output/checkpoint-...
```

For each checkpoint directory, they load `AutoConfig` and `AutoModel`, then compute two layer-level scores from the full query/key projections:

- **symmetry:** fraction of squared matrix energy in the symmetric part of `Wq Wk^T`;
- **directionality:** normalized imbalance between unusually large row norms and column norms.

These notebook scores are not exactly the same aggregation as the live callback:

- the callback logs per-head geometry and summarizes heads;
- the notebooks build a full hidden-width product for each layer and store one symmetry and one directionality value per layer.

The committed `_results/custom-models/*.pkl` files cover:

- BERT-mini and BERT-base;
- encoder and decoder;
- Jigsaw, Wikipedia, and RedPajama;
- ordinary initialization.

The full checkpoint directories themselves are no longer committed. Git history records that checkpoint files were removed from large-file storage, leaving the derived score files and W&B loss export.

## 12. Evidence for the completed runs

The W&B CSV contains 1,000 logged loss values per run, from optimizer step 200 through step 200,000. It covers this complete matrix:

| Size | Mode | Jigsaw | Wikipedia | RedPajama |
|---|---|---|---|---|
| BERT-mini | encoder | ordinary + symmetric | ordinary + symmetric | ordinary + symmetric |
| BERT-mini | decoder | ordinary + symmetric | ordinary + symmetric | ordinary + symmetric |
| BERT-base | encoder | ordinary + symmetric | ordinary + symmetric | ordinary + symmetric |
| BERT-base | decoder | ordinary + symmetric | ordinary + symmetric | ordinary + symmetric |

That is `2 x 2 x 3 x 2 = 24` complete recorded runs.

The last logged training losses at step 200,000 are shown below as `ordinary / symmetric-init`. These are training-interval losses, not validation results.

| Size | Mode | Jigsaw | Wikipedia | RedPajama |
|---|---|---:|---:|---:|
| BERT-mini | encoder | 2.7822 / 2.7580 | 0.9845 / 0.8119 | 1.1063 / 0.9067 |
| BERT-mini | decoder | 4.2366 / 4.2187 | 1.9035 / 1.8069 | 2.0448 / 2.0289 |
| BERT-base | encoder | 1.4195 / 1.4303 | 0.2561 / 0.2470 | 0.2973 / 0.2738 |
| BERT-base | decoder | 2.9615 / 2.9783 | 1.1747 / 1.1729 | 1.4011 / 1.4004 |

BERT-large support was added to `train.py` later than these committed custom-run artifacts. There is no equivalent large-model column in the CSV and no `bert-large-...pkl` custom result, so the repository does not demonstrate that a large run was completed.

## 13. CLI reference

The current parser exposes:

| Argument | Required/default | Accepted values / purpose |
|---|---|---|
| `--train` | required | `wiki`, `red_pajama`, or a directory containing `jigsaw.json.gz`. |
| `--model-save` | required | Root directory for variant checkpoints and the final top-level save. |
| `--model_name` | default `bert_small` | `bert_small`, `bert`, `bert_large`. |
| `--mode` | default `encoder` | `encoder` or `decoder`. |
| `--device_batch_size` | default `32` | Per-process microbatch size. |
| `--gradient_accumulation_steps` | default `8` | Microbatches per optimizer update. |
| `--init` | default omitted | Only optional value is `symmetric-init`. |
| `--checkpoint` | default omitted | Trainer checkpoint path to resume. |
| `--local-rank` | default `0` | Parsed but not used to set the script's rank. Environment variables are used instead. |

A command expressing the intended interface is:

```bash
python train.py \
  --train wiki \
  --model-save models/wiki \
  --model_name bert_small \
  --mode encoder \
  --device_batch_size 32 \
  --gradient_accumulation_steps 8 \
  --init symmetric-init
```

This shows the arguments but, with the current code, is not by itself a guaranteed working launch command because of the required environment values and distributed barriers discussed above.

## 14. Reproducibility and interpretation checklist

Anyone reproducing or extending the experiments should decide explicitly whether to preserve the implementation exactly or correct likely mistakes. The choice changes the scientific comparison.

### Preserve for behavioral reproduction

- Use the folder's pinned package versions or record any replacements.
- Use exactly 200,000 optimizer steps.
- Record device batch, accumulation, and world size together.
- Preserve the masked collator in decoder mode if matching the recorded objective.
- Preserve the character-spacing transformation if matching the text actually produced by the written mapping code.
- Preserve the custom layer's PyTorch initialization if matching the current symmetric-initialization implementation.
- Retain enough checkpoints if reproducing the checkpoint-by-checkpoint figures; `save_total_limit=1` is insufficient.

### Correct for a cleaner new experiment

- Pass Wikipedia `x["text"]` and RedPajama `x["raw_content"]` directly to the tokenizer.
- Decide whether decoder training should use normal full causal labels (`mlm=False` or a causal-LM collator) instead of sparse masked labels.
- Remove Jigsaw class labels from the language-model dataset, or add a real classification objective if toxicity prediction is intended.
- Initialize the distributed process group before any barrier, and make barriers conditional when running one process.
- Set one explicit seed in `TrainingArguments` as well as before model construction.
- Reinitialize the replacement attention modules with BERT's initializer if query/key equality is meant to be the only experimental change; also zero or copy biases as required by the intended definition.
- Include tokenizer/config revisions in the dataset-cache key.
- Save final models inside run-specific directories.
- Add a held-out dataset and evaluation metrics if comparing language-model quality.
- Guard custom W&B logging to the world-process-zero rank.

Corrected runs should be labeled as a new experiment series; they would not be strictly comparable to the committed training curves.

## 15. What the repository cannot establish

The following information is not committed and cannot be inferred reliably:

- exact GPU/accelerator type and number of devices for each run;
- exact `WORLD_SIZE`, device batch, and accumulation used by every recorded run;
- exact Hugging Face revisions of the configurations, tokenizer, and datasets at training time;
- whether the experimental cluster included wrapper code that initialized distributed training before `train.py`;
- complete optimizer/checkpoint state, because the checkpoint directories were removed;
- validation performance, because no evaluation was run;
- exact data order across interruptions, especially for resumed RedPajama streams.

The committed W&B export is strong evidence for the run names, 200-step logging cadence, 200,000-step completion, and training losses. It is not enough to reconstruct all runtime state.

## 16. Bottom line

The custom training pipeline is a controlled architecture-and-data comparison centered on the geometry of `Q^T K` during from-scratch BERT training. Its core experimental axes are model size, bidirectional versus causal attention, corpus, and query/key-equal initialization. The live callback and later checkpoint notebooks make the geometry observable throughout training.

The most important interpretation is that these are language-modeling runs, including Jigsaw; the decoder objective is unusual because it combines causal BERT with masked-data labels; and the so-called symmetric condition changes both query/key geometry and projection initialization details. The committed data convincingly records 24 small/base runs to 200,000 steps, while hardware, exact distributed batch size, and full checkpoints are not preserved.
