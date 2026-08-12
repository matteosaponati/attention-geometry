# How the experiments were actually executed: distributed-training audit

This document answers a narrower question than the general training overview:

> Did the custom-model experiments actually use distributed training, or was distributed support added later?

For the model architecture, datasets, initialization methods, hyperparameters, and full training pipeline, see the [general custom-model training overview](custom-models-training-overview.md). This audit focuses on the execution history of the code in [`custom-models-training`](../custom-models-training/).

The answer depends on which experiment phase is meant.

## 1. Conclusion

### Original BERT-mini and BERT-base experiments

The 24 original runs used a **non-distributed Trainer process with `world_size = 1`**, not multi-process PyTorch Distributed Data Parallel (DDP).

This conclusion has high confidence because three independent pieces of evidence agree:

1. The final checkpoint trees contain `rng_state.pth`, the filename Hugging Face Transformers `4.39.1` uses when `world_size <= 1`. A distributed run would use rank-specific files such as `rng_state_0.pth`, `rng_state_1.pth`, and so on.
2. The first committed training implementation has no distributed import, process-group initialization, rank handling, barriers, DDP backend, or distributed launcher. It simply calls `Trainer.train()`.
3. The paper describes batch size `32` with eight accumulation steps as an effective batch of `256`. That arithmetic contains no world-size multiplier and matches the original non-DDP code exactly.

The strongest defensible wording is:

> The original paper runs were executed with Hugging Face Trainer at distributed world size one. They were not multi-process DDP runs. They were most likely one GPU per run, although the surviving files cannot completely exclude single-process multi-GPU `DataParallel`.

### Later BERT-large extension

BERT-large is a separate, less certain case.

- BERT-large was not present in the original February 2025 experiment artifacts or arXiv v1.
- Distributed-training work was added and debugged in March 2025.
- BERT-large support was added in May 2025.
- The revised June 2025 paper reports BERT-large results.

This chronology shows that DDP support was available or being attempted before the large-model follow-up. It does **not** prove that the reported BERT-large runs actually used DDP. No BERT-large checkpoint, RNG-state filename, W&B export, launcher, or system metadata is committed. The current DDP path also has startup problems, so its presence alone is not proof of successful use.

The correct status for BERT-large is therefore:

> Distributed execution was likely considered or intended for the later follow-up, but the repository does not contain enough run-level evidence to say whether BERT-large actually ran with DDP.

## 2. What “distributed training” means here

Several different forms of parallel work can be confused:

| Execution style | What happens | Is it distributed training? |
|---|---|---|
| One process on one GPU | One Python process trains one model on one GPU. | No. |
| One process with PyTorch `DataParallel` | One process splits minibatches over multiple local GPUs. | Multi-GPU, but not multi-process DDP. |
| Multi-process DDP | One process per device holds a model replica; gradients are synchronized across a process group. | Yes. |
| Independent jobs | Different GPUs or cluster jobs train different model/dataset/initialization combinations at the same time. | No. The study runs are parallel, but each run is independent. |
| Model/FSDP/tensor parallelism | One model is partitioned across devices. | Yes, but there is no evidence this project used it. |

This audit uses “distributed training” to mean multi-process DDP or another process-group-based scheme for a **single model run**.

It is entirely possible that several of the 24 independent experiment jobs ran at the same time on different machines or GPUs. That would reduce total experiment wall time without making an individual run distributed. No scheduler or job-launch scripts survive, so experiment-level concurrency cannot be reconstructed.

## 3. Evidence hierarchy

The conclusion is based on evidence in this order:

1. **Checkpoint structure:** run-produced files are stronger than later source-code cleanup.
2. **Dated result artifacts:** they establish when the completed experiments already existed.
3. **The source version closest to those artifacts:** it shows the intended execution path.
4. **The paper's experimental appendix:** it independently describes the effective batch.
5. **Later source history:** it explains why the current file contains distributed code but cannot rewrite the history of earlier runs.

The current `train.py` is not treated as a perfect record of the original launch. The repository README explicitly calls this a cleanup of the experimental repository and warns that its results may differ.

## 4. Timeline

| Date | Repository/paper event | What it tells us |
|---|---|---|
| 23 Dec 2024 | Custom-model score notebooks are added. | Custom training/checkpoint analysis was already underway before the trainer was published in this repository. |
| 28 Jan 2025 | Twelve derived score files for BERT-mini/base, encoder/decoder, and three datasets are committed. | The ordinary-initialization checkpoint analyses were complete before any committed DDP code. |
| 11 Feb 2025 | Final `checkpoint-200000` trees for all 24 ordinary/symmetric runs are briefly committed through Git LFS. | All original BERT-mini/base runs had finished before distributed support appeared. |
| 12 Feb 2025, 07:00 | The training code is first committed. | This version is single-process and has no distributed constructs. |
| 12 Feb 2025, 11:35 | The W&B loss export for the 24 runs is committed. | All 24 curves reach 200,000 steps. |
| 15 Feb 2025 | arXiv v1 is submitted. | It reports two custom sizes: BERT-mini and BERT-base. |
| 19 Mar 2025 | Commit `continue runs` adds checkpoint resume support and changes microbatch/accumulation values while preserving 256 sequences per update. | Later work involved restarting or extending runs, still before DDP was introduced. |
| 21 Mar 2025, 14:13 | Commit `Parallel runs` first imports `torch.distributed`, adds rank-zero behavior and barriers. | This is the first committed attempt at multi-process execution, more than a month after the 24 original final checkpoints. |
| 21 Mar 2025 | Several follow-up commits add rank arguments/environment handling, switch Gloo to NCCL, then remove distributed initialization “for debugging.” | Distributed support was being actively debugged, not merely documenting an already stable original launch. |
| 23 Mar 2025 | A standalone `test_dist.py` is added and expanded to test NCCL, Gloo, and MPI; `train.py` is finally set to Gloo. | Backend/process-group compatibility was still under investigation. |
| 20 May 2025 | BERT-large support is added to `train.py`. | The 24-layer follow-up postdates the DDP work. |
| 3 Jun 2025 | arXiv v2 is submitted and now reports BERT-large results. | Large-model experiments are later than the original artifact set and need a separate confidence assessment. |

Relevant commits:

- [original non-distributed trainer (`b4c1b5c`)](https://github.com/matteosaponati/attention-geometry/commit/b4c1b5c474bbe66f8559d80ba66e0d90d998b59f)
- [24 final checkpoint trees added (`d2ed8d6`)](https://github.com/matteosaponati/attention-geometry/commit/d2ed8d61c0cca23cf60ccdd925f35a75bf536b8b)
- [24 final checkpoint trees removed from LFS (`181ae67`)](https://github.com/matteosaponati/attention-geometry/commit/181ae67d1990af20cb96c1656533e76de9bc9fda)
- [first distributed attempt, “Parallel runs” (`6f60fcb`)](https://github.com/matteosaponati/attention-geometry/commit/6f60fcb3affadbe3531833ff4af4619f8d9ee187)
- [Gloo backend selected (`c686182`)](https://github.com/matteosaponati/attention-geometry/commit/c6861828d87f4aa9557d61834c8a5e28100ecae4)
- [BERT-large added (`9b7528b`)](https://github.com/matteosaponati/attention-geometry/commit/9b7528bdb65a5b5102c50213cb9e2697f3a315d9)

## 5. Direct checkpoint evidence: `world_size` was one

The strongest evidence comes from the final checkpoints briefly added in commit `d2ed8d6`.

There are exactly 24 final checkpoint directories:

```text
2 model sizes
x 2 modes
x 3 datasets
x 2 initializations
= 24 checkpoint-200000 directories
```

Every directory has this RNG filename:

```text
rng_state.pth
```

None has rank-specific names such as:

```text
rng_state_0.pth
rng_state_1.pth
```

This matters because the pinned training dependency is Transformers `4.39.1`. Its Trainer saves RNG state according to this branch:

```python
if self.args.world_size <= 1:
    torch.save(rng_states, os.path.join(output_dir, "rng_state.pth"))
else:
    torch.save(
        rng_states,
        os.path.join(output_dir, f"rng_state_{self.args.process_index}.pth"),
    )
```

See the official [Transformers `v4.39.1` Trainer source](https://github.com/huggingface/transformers/blob/v4.39.1/src/transformers/trainer.py).

Therefore, the Trainer state that produced each surviving original checkpoint saw:

```text
world_size <= 1
```

For normal CUDA training, this means no multi-process DDP group was active.

### What this does not prove

`world_size = 1` does not mathematically prove that only one physical GPU was visible. Older Trainer versions could wrap a model with same-process `torch.nn.DataParallel` when multiple GPUs were visible, while still having distributed world size one.

The repository has no saved W&B system metadata, `n_gpu` field, `CUDA_VISIBLE_DEVICES`, scheduler script, or console log that settles this. The one-GPU conclusion is therefore slightly weaker than the no-DDP conclusion.

## 6. The original training code was not distributed

The first committed trainer, `b4c1b5c`, contains:

```python
args = TrainingArguments(
    max_steps=200_000,
    per_device_train_batch_size=32,
    gradient_accumulation_steps=8,
    ...
)

trainer = Trainer(...)
trainer.train()
```

It does not contain any of the following:

- `import torch.distributed`;
- `torch.distributed.init_process_group(...)`;
- `dist.barrier()`;
- `RANK`, `LOCAL_RANK`, or `WORLD_SIZE` handling;
- `ddp_backend` or `ddp_timeout`;
- DeepSpeed, FSDP, tensor parallelism, or model parallelism;
- `torchrun`, `accelerate launch`, or a cluster launcher.

The README published on the same day tells users to launch the script directly:

```bash
python train.py ...
```

It does not show `torchrun`, `accelerate launch`, `srun`, or `mpirun`.

The trainer was committed after the completed checkpoints, so it is a cleaned record rather than an immutable snapshot of the exact private job. Nevertheless, its execution model agrees with the checkpoint filename evidence.

## 7. The paper's batch arithmetic agrees with one process

The experimental appendix of [arXiv v1](https://arxiv.org/pdf/2502.10927v1) states that the models were trained with:

- batch size `32`;
- eight gradient-accumulation steps;
- effective batch size `256` before each parameter update.

That is exactly:

```text
32 x 8 = 256
```

For DDP, the global effective batch would normally be:

```text
per-process batch x accumulation x world size
```

With the code defaults, a DDP run would therefore have:

```text
32 x 8 x world_size = 256 x world_size
```

If `world_size` were 2, 4, or 8, the global batches would be 512, 1,024, or 2,048—not 256.

The paper does not mention reducing the per-process batch to compensate for DDP. The original code did not expose a world size or distributed launcher. Its stated effective batch therefore independently supports `world_size = 1`.

[arXiv v2](https://arxiv.org/pdf/2502.10927v2) repeats the same 32-by-8-to-256 training description after adding BERT-large. Neither paper version identifies GPU type, GPU count, node count, launcher, or distributed backend.

## 8. The completed artifacts predate distributed code

The order of commits rules out the current DDP code as the implementation that produced the original 24 artifacts:

```text
28 Jan: derived mini/base checkpoint scores committed
11 Feb: 24 final checkpoints committed
12 Feb: 24 W&B curves committed
15 Feb: paper v1 submitted
21 Mar: first torch.distributed code committed
```

By the time `torch.distributed` first appeared, the original experiment curves, final checkpoints, and derived scores already existed.

This is the most important historical distinction:

> The existence of DDP code at repository HEAD does not imply that DDP produced the February experiment artifacts.

## 9. What happened in March: a later DDP attempt

The distributed code arrived as a sequence of rapid troubleshooting commits, not as part of the original trainer.

### 9.1 First attempt

Commit `6f60fcb`, named `Parallel runs`, added:

- `import torch.distributed as dist`;
- `dist.get_rank()` checks so only rank zero creates files and initializes W&B;
- barriers around shared tokenization and training startup;
- run-ID-specific output directories;
- configurable per-device batch and accumulation values.

This version called distributed APIs without explicitly initializing a process group. It could not run standalone unless some surrounding execution environment initialized the group first.

### 9.2 Rank and process-group debugging

Later commits on 21 March:

1. replaced `dist.get_rank()` with CLI/environment rank values;
2. added `RANK`, `LOCAL_RANK`, and `WORLD_SIZE` handling;
3. added `init_process_group("gloo")`;
4. changed it to `init_process_group("nccl")`;
5. removed distributed initialization and barriers “for debugging”;
6. removed manual W&B initialization while debugging.

That back-and-forth is evidence of an implementation under development. It is not evidence that the earlier paper jobs secretly used the final DDP path.

### 9.3 Backend testing and Gloo

On 23 March, `test_dist.py` was introduced to print backend availability, initialize a selected backend, and test a barrier. The training script then selected:

```python
ddp_backend="gloo"
ddp_timeout=60
```

The commit history establishes that NCCL and Gloo were tried. It does not record why Gloo won. The most reasonable interpretation is environment/backend compatibility troubleshooting, but that is an inference, not a documented experimental choice.

## 10. Why the original experiments most likely did not need DDP

The repository never states a direct rationale such as “we used one GPU because...”. The following explanation is an inference from the design and should be presented as such.

### 10.1 The original models were modest enough for one device

The original paper used approximately:

- 11.2M parameters for BERT-mini;
- 109.5M parameters for BERT-base.

With sequence length 512 and fp16 enabled, these are realistic single-accelerator training targets. Gradient accumulation reduced the memory required by each forward/backward pass.

### 10.2 Gradient accumulation already produced the desired batch

The experiment wanted an effective batch of 256. Instead of synchronizing several DDP replicas, it used:

```text
microbatch 32 x accumulation 8 = effective batch 256
```

This preserves a clear optimizer-step definition and avoids cross-process synchronization.

### 10.3 The experiment matrix is naturally job-parallel

There were 24 independent runs. If several GPUs or nodes were available, the simplest throughput strategy was to put different configurations on different devices:

```text
GPU/job 1 -> BERT-mini encoder Wikipedia ordinary
GPU/job 2 -> BERT-mini encoder Wikipedia symmetric
GPU/job 3 -> BERT-base decoder Jigsaw ordinary
...
```

This parallelizes the overall study without changing an individual run's effective batch, sampler, masking stream, or gradient semantics.

### 10.4 DDP would have changed the batch unless compensated

Using the original values unchanged under `world_size = 4` would increase the global effective batch from 256 to 1,024. There is no matching learning-rate scaling or documented per-rank batch adjustment.

For a scientific comparison concerned with training dynamics, silently changing global batch would be undesirable. Keeping each run at world size one is the simplest way to keep the stated training setup consistent.

## 11. Why distributed support was added later

The repository does not contain an explicit design note, so only a bounded inference is possible.

The sequence is:

```text
19 Mar: “continue runs” and resume support
21 Mar: “Parallel runs” and DDP/rank work
23 Mar: backend diagnostics
20 May: BERT-large support
3 Jun: paper v2 with BERT-large results
```

This suggests distributed work was introduced for later continuation, scaling, or follow-up experiments—potentially including the 24-layer model—rather than for the already completed original 24 runs.

DDP could reduce wall-clock time by dividing each global batch over multiple processes. It would not shard BERT-large parameters or optimizer state; ordinary DDP replicates the full model on every device. Its main benefit here would be throughput, not making an otherwise-too-large model fit.

The final Gloo setting and standalone backend test suggest cluster/process-group compatibility mattered. The repository does not preserve enough operational context to say more.

## 12. BERT-large: what can and cannot be claimed

### Confirmed

- BERT-large was absent from the February checkpoint and W&B artifact set.
- arXiv v1 says two custom BERT sizes.
- DDP experimentation occurred in March.
- `bert_large` was added to the code on 20 May.
- arXiv v2 says three sizes and reports 24-layer encoder results.

### Not confirmed

- number or type of GPUs used by BERT-large;
- DDP world size;
- per-process batch if DDP was used;
- launch command;
- whether Gloo, NCCL, or no process group was used;
- whether an uncommitted wrapper initialized the process group;
- whether the public cleanup script exactly matches the large-run script.

### Best assessment

The code chronology makes a distributed BERT-large run plausible, but not demonstrable. The paper's repeated effective-batch claim of 256 is more naturally consistent with one process, unless the launch changed the per-process batch to compensate. Without the large checkpoint's RNG filenames or W&B system/config record, choosing either answer as certain would be overclaiming.

## 13. Why the current `train.py` is not proof of successful DDP

Current HEAD contains distributed-looking code:

- rank environment variables;
- `torch.distributed.barrier()`;
- `ddp_backend="gloo"`;
- a DDP timeout;
- rank-zero-only final saving.

But it also has problems:

1. `train.py` does not explicitly call `init_process_group()`.
2. The Wikipedia path calls `dist.barrier()` before `TrainingArguments` can initialize distributed state through Accelerate.
3. A direct one-process `python train.py ...` launch can reach a barrier without a process group.
4. The custom W&B callback calls `wandb.log()` without a world-process-zero guard.
5. The README still documents a direct Python launch rather than `torchrun` or `accelerate launch`.

Therefore, HEAD is best understood as a later, partially stabilized distributed adaptation of a single-process experiment script. It should not be used as historical evidence that all reported experiments used DDP.

## 14. Recommended wording for the paper or repository

For the original runs:

> BERT-mini and BERT-base experiments were trained with Hugging Face Trainer at distributed world size one. We used a microbatch of 32 and accumulated gradients for eight steps, yielding an effective batch of 256. The surviving records do not identify the accelerator model and do not fully exclude same-process multi-GPU DataParallel, although one GPU per run is the most likely setup.

For BERT-large:

> The repository does not preserve sufficient run metadata to determine whether the later BERT-large experiments used DDP. Distributed support was developed before BERT-large was added, but no large-run checkpoint or launcher is available to verify its world size.

For the overall experiment matrix:

> Multiple independent configurations may have been executed concurrently as separate jobs; this is experiment-level parallelism and should not be described as distributed training of an individual model.

## 15. What would settle the remaining uncertainty

Any one of the following original records would resolve the BERT-large and physical-GPU questions:

- a BERT-large checkpoint directory showing `rng_state.pth` versus `rng_state_<rank>.pth`;
- `training_args.bin` loaded from the actual large run;
- the W&B run overview/config/system metadata;
- the exact `torchrun`, `accelerate`, SLURM, or Python command;
- logs containing `world_size`, `n_gpu`, `RANK`, or Accelerate distributed type;
- the job submission script or container command;
- confirmation from the experiment operator.

The repository's linked [W&B project](https://wandb.ai/sagerpascal/attention-geometry/) is the most likely place for this metadata, but only the loss CSV is committed locally. The dynamic project page was not accessible during this audit, so it could not be used to resolve the remaining ambiguity.

## 16. Final answer in one sentence

The original 24 BERT-mini/base experiments were not multi-process distributed runs—they were saved with `world_size = 1`; distributed support was added later for continuation/scaling work, while whether the later BERT-large extension actually used DDP remains unproven from the surviving records.
