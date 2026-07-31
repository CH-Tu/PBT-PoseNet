# PBT-PoseNet
Enhancing the Generalization of Deep Camera Pose Regression via Population Based Training

## Packages
```
torch       2.6.0
torchvision 0.21.0
ray         2.45.0
kornia      0.8.0
matplotlib
easydict
```

## Configuration

### Baseline
```
dataset             the class name of the dataset in datasets.py
root                the root directory of the dataset
scene               the scene in the dataset
resize              resize the short edge of image to the given number
mean                RGB mean of training images
std                 RGB standard deviation of training images
batch_size          batch size
num_workers         how many subprocesses to use for data loading
pin_memory          if True, the data loader will copy Tensors into CUDA pinned memory before returning them
pretrained_weights  pretrained weights for the model
frozen_layers       the number of the model layers whose weights are to be frozen
lr                  learning rate
weight_decay        weight decay
epochs              training epochs
```

### PBT
```
dataset                 the class name of the dataset in datasets.py
root                    the root directory of the dataset
scene                   the scene in the dataset
resize                  resize the short edge of image to the given number
mean                    RGB mean of training images
std                     RGB standard deviation of training images
val_batch_size          batch size for validation
num_workers             how many subprocesses to use for data loading
pin_memory              if True, the data loader will copy Tensors into CUDA pinned memory before returning them
pretrained_weights      pretrained weights for the model
epochs                  training epochs
resources               set how many CPUs and GPUs are available for each trial
num_samples             the number of trials
checkpoint_num_to_keep  the number of checkpoints to keep on disk
checkpoint_interval     number of epochs between checkpoints
pbt_args
    time_attr              time unit attribute (here 1 training_iteration = 1 epoch)
    metric                 objective value attribute
    mode                   one of {min, max}, whether the objective is minimized or maximized
    perturbation_interval  models are considered for perturbation at this interval of time_attr
    hyperparam_mutations   hyperparameter search space
    quantile_fraction      parameters are transferred from the top fraction of trials to the bottom fraction
    resample_probability   the probability of resampling from the hyperparameter space when applying mutation
    perturbation_factors   scaling factors to choose between when mutating a continuous hyperparameter
```

## Scripts

### `train_baseline.py`
Train PoseNet with a fixed set of hyperparameters.
```shell
python train_baseline.py --config baseline_chess --output_name baseline_chess
```

### `pbt.py`
Train PoseNet with Population Based Training (PBT).
```shell
python pbt.py --config pbt_chess --output_name pbt_chess
```

### `pbt_replay.py`
Train PoseNet with a hyperparameter PBT policy.
```shell
python pbt_replay.py --config pbt_chess --output_name pbt_replay_chess --policy_txt ray_results/pbt_chess/pbt_policy_<trial_id>.txt
```

### `test.py`
Evaluate a trained model and show the testing median error of position and orientation.
```shell
python test.py --config baseline_chess --pt results/baseline_chess/baseline_chess.pt
```