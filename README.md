# Label-efficient Single Photon Image Classification via Active Learning

This repository provides the implementation of an active learning framework for label-efficient single-photon image classification. It includes data organization, single-photon simulation, dataset splitting, active sample selection, model training, checkpoint evaluation, and result aggregation.

The main experiment trains a classifier with a limited annotation budget. In each active learning round, the model selects informative unlabeled sample groups, adds them to the labeled set, retrains the classifier, and evaluates classification performance under different photon-count conditions.

---

## 1. Code Structure

```text
AL_SPI-main/
├── train.py                         # Main active learning training entry
├── dataset_model.py                 # Dataset and model loading
├── utils.py                         # Training, evaluation, checkpoint utilities
├── cifar_resnet_1.py                # ResNet backbone definitions
├── res_array.py                     # Aggregate results from multiple runs
├── eval_checkpoint.py               # Evaluate a single checkpoint
├── eval_all_sims_checkpoints.py     # Batch evaluation over simulations/runs
├── samplings/
│   └── sampling_strategy.py         # Active learning sampling strategies
├── scripts/
│   └── run_real_sim_batch.sh        # Batch training script
│   
├── data/
│   ├── data_process/
│   │   ├── generate_diffframes_lidar2.py
│   │   ├── split_dataset_train_test.py
│   │   └── split_high_medium_low.py
│   ├── SPI-Data/                    # Raw multi-frame single-photon data
│   ├── AL_data_5photon/             # Generated data: 1 truth + 5 simulations
│   └── SPD_real/                    # Final dataset used for training/testing
├── pretrain/
│   └── res50_byol_eman_200ep.pth.tar
├── res/                             # Experiment outputs
└── requirements.txt
```

---

## 2. Environment

Recommended environment:

```bash
conda create -n sp_lidar python=3.9 -y
conda activate sp_lidar
pip install -r requirements.txt
```

Example PyTorch installation for CUDA 12.8:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
```

---

## 3. Data Preparation

Only the required steps are listed here.

### Step 1: Generate single-photon simulation data

The data generation script creates one real/truth sample and five simulated samples for each group.

```bash
cd data/data_process
python generate_diffframes_lidar2.py \
```

Each simulated `.npz` stores the reconstructed depth and sparse SPAD representation, including:

```text
tBinMax, binDuration, sbr, meanSigDetect, depth,
spad_data, spad_coords, spad_fill_value, spad_shape, msppp
```

### Step 2: Split train/test set

```bash
python split_dataset_train_test.py \
  --source_dir ../AL_data_5photon \
  --output_dir ../SPD_real \
  --train_ratio 0.7 \
  --seed 42 \
  --overwrite
```

Expected output:

```text
SPD_real/
├── train/
│   ├── 0/
│   ├── 1/
│   └── ...
└── test/
    ├── 0/
    ├── 1/
    └── ...
```

### Step 3: Split high / medium / low photon-condition test sets

```bash
python split_high_medium_low.py \
  --source_dir ../SPD_real/test \
  --output_dir ../SPD_real \
  --overwrite
```

Expected output:

```text
SPD_real/
├── train/
├── test/
├── high/
├── medium/
└── low/
```

---

## 4. Training

Run one active learning experiment:

```bash
python train.py \
  --expid 1 \
  --sampling_strategy batch_inconsistency_learnability \
  --outpath_base ./res/sim4/test/ \
  --dataset_name SPD_real \
  --dataset_path ./data/SPD_real/ \
  --test_split test \
  --num_generate_photon 4 \
  --al_budget "[20]*10" \
  --train_eps 100 \
  --lr 0.005 \
  --cls_lr 0.1 \
  --weight_decay 0.0 \
  --milestone '60,80' \
  --early_stop 100 \
  --batchsize_train 64 \
  --grad_accu 1 \
  --batchsize_al_forward 128 \
  --batchsize_evaluation 128 \
  --training_mode 2 \
  --classifier_type Linear \
  --classifier_dim '512,512,11' \
  --network res18 \
  --selfmodel_path ./pretrain/res50_byol_eman_200ep.pth.tar \
  --test_independent 1
```

Important arguments:

| Argument | Description |
|---|---|
| `--sampling_strategy` | Active learning strategy. |
| `--num_generate_photon` | Number of simulated views used for each truth sample. |
| `--test_split` | Test split: `test`, `high`, `medium`, or `low`. |
| `--al_budget` | Number of newly selected samples in each active learning round. |
| `--classifier_dim` | Classifier dimensions. The last value should match the number of classes. |
| `--test_independent 1` | Evaluate each test `.npz` independently. |

---

## 5. Batch Experiments

A typical batch script is provided in:

```text
scripts/run_real_sim_batch.sh
```

Example setting:

```bash
sampling_methods=('batch_inconsistency_learnability')
test_splits=('test')
num_photon_list=(4)
```

Run:

```bash
cd scripts
bash run_real_sim_batch.sh
```

---

## 6. Active Learning Strategy

The proposed strategy is implemented in:

```text
samplings/sampling_strategy.py
```

For each candidate sample group, the model predicts labels under multiple photon conditions. The method combines:

1. **Prediction uncertainty**: whether the model is uncertain about the class label.
2. **Condition inconsistency**: whether predictions are unstable across different simulated photon conditions.

The final score is:

```text
score = alpha * normalized_inconsistency
      + (1 - alpha) * normalized_uncertainty
```

The weight can be controlled by:

```bash
--alpha 0.5
```

---

## 7. Evaluation

### Evaluate a single checkpoint

```bash
python eval_checkpoint.py \
  --dataset_name SPD_real \
  --dataset_path ./data/SPD_real/ \
  --test_split low \
  --test_independent 1 \
  --checkpoint_path ./res/sim4/test/SPD_real/SPD_real_batch_inconsistency_learnability_exp1_training_strategy2/checkpoint_200_.pth.tar \
  --batchsize_evaluation 128 \
  --classifier_type Linear \
  --classifier_dim 512,512,11 \
  --network res18
```

### Batch evaluation over multiple simulation settings

`eval_all_sims_checkpoints.py` is used to evaluate checkpoints from multiple simulation settings and multiple experimental runs without retraining the model.

Example:

```bash
python eval_all_sims_checkpoints.py \
  --dataset_name SPD_real \
  --dataset_path ./data/SPD_real/ \
  --test_split low \
  --test_independent 1 \
  --ckpt_split test \
  --res_root ./res \
  --sampling_strategy batch_inconsistency_learnability \
  --sim_list 1,2,3,4,5 \
  --exp_list 1,2,3 \
  --batchsize_evaluation 128 \
  --classifier_type Linear \
  --classifier_dim 512,512,11 \
  --network res18 \
  --save_dir ./res/eval_low_from_test
```

---
## 8. Outputs

Training saves results under `res/`.

A typical output folder is:

```text
res/sim4/test/SPD_real/SPD_real_batch_inconsistency_learnability_exp1_training_strategy2/
├── acc.npy
├── alidx.npy
├── checkpoint_20_.pth.tar
├── checkpoint_40_.pth.tar
└── ...
```

| File | Description |
|---|---|
| `acc.npy` | Accuracy over active learning rounds. |
| `alidx.npy` | Selected labeled sample indices. |
| `checkpoint_*.pth.tar` | Model checkpoint at different annotation budgets. |

---

## 9. Notes

- `--num_generate_photon n` means the dataset loader reads one truth sample and `n` simulated samples for each training group.
- If CUDA out-of-memory occurs, reduce `--batchsize_train` and `--batchsize_al_forward`.
- If the test split contains independent `.npz` files rather than full sample groups, use `--test_independent 1`.
- For fair comparison, different active learning strategies should use the same initial labeled set and the same experimental seeds.


