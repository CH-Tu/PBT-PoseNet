import torch
from torchvision.transforms import v2
from ray import tune
from easydict import EasyDict

seven_scenes = {
    'class_name': 'SevenScenes',
    'root': r'/home/user/Datasets/7-Scenes'
}
cambridge_landmarks = {
    'class_name': 'CambridgeLandmarks',
    'root': r'/home/user/Datasets/Cambridge Landmarks'
}

"""Baseline.

Configs:
    dataset (str): The class name of the dataset in datasets.py.
    root (str): The root directory of the dataset.
    scene (str): The scene in the dataset.
    resize (int): Resize the short edge of image to the given number.
    mean (list): RGB mean of training images.
    std (list): RGB standard deviation of training images.
    batch_size (int): Batch size.
    num_workers (int): How many subprocesses to use for data loading.
    pin_memory (bool): If True, the data loader will copy Tensors into CUDA pinned memory before returning them.
    pretrained_weights (Weights, str): Pretrained weights for the model.
    frozen_layers (int): The number of the model layers whose weights are to be frozen.
    lr (float): Learning rate.
    weight_decay (float): Weight decay.
    epochs (int): Training epochs.
"""

# 7-Scenes Chess

baseline_chess = EasyDict()
baseline_chess.dataset = seven_scenes['class_name']
baseline_chess.root = seven_scenes['root']
baseline_chess.scene = 'chess'
baseline_chess.resize = 256
baseline_chess.mean = [0.5008, 0.4412, 0.4457]
baseline_chess.std = [0.2034, 0.2243, 0.2128]
baseline_chess.batch_size = 32
baseline_chess.num_workers = 1
baseline_chess.pin_memory = True
baseline_chess.pretrained_weights = 'DEFAULT'
baseline_chess.frozen_layers = 0
baseline_chess.lr = 1e-3
baseline_chess.weight_decay = 1e-2
baseline_chess.epochs = 400

baseline_chess.transform = v2.Compose([
    v2.Resize(baseline_chess.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=baseline_chess.mean, std=baseline_chess.std)
])
baseline_chess.train_dataset_args = {
    'root': baseline_chess.root,
    'scene': baseline_chess.scene,
    'train': True,
    'transform': baseline_chess.transform
}
baseline_chess.test_dataset_args = {
    'root': baseline_chess.root,
    'scene': baseline_chess.scene,
    'train': False,
    'transform': baseline_chess.transform
}

# 7-Scenes Fire

baseline_fire = EasyDict()
baseline_fire.dataset = seven_scenes['class_name']
baseline_fire.root = seven_scenes['root']
baseline_fire.scene = 'fire'
baseline_fire.resize = 256
baseline_fire.mean = [0.5220, 0.4618, 0.4210]
baseline_fire.std = [0.2314, 0.2379, 0.2261]
baseline_fire.batch_size = 16
baseline_fire.num_workers = 1
baseline_fire.pin_memory = True
baseline_fire.pretrained_weights = 'DEFAULT'
baseline_fire.frozen_layers = 0
baseline_fire.lr = 1e-3
baseline_fire.weight_decay = 1e-2
baseline_fire.epochs = 400

baseline_fire.transform = v2.Compose([
    v2.Resize(baseline_fire.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=baseline_fire.mean, std=baseline_fire.std)
])
baseline_fire.train_dataset_args = {
    'root': baseline_fire.root,
    'scene': baseline_fire.scene,
    'train': True,
    'transform': baseline_fire.transform
}
baseline_fire.test_dataset_args = {
    'root': baseline_fire.root,
    'scene': baseline_fire.scene,
    'train': False,
    'transform': baseline_fire.transform
}

# 7-Scenes Heads

baseline_heads = EasyDict()
baseline_heads.dataset = seven_scenes['class_name']
baseline_heads.root = seven_scenes['root']
baseline_heads.scene = 'heads'
baseline_heads.resize = 256
baseline_heads.mean = [0.4566, 0.4499, 0.4581]
baseline_heads.std = [0.2743, 0.2720, 0.2618]
baseline_heads.batch_size = 8
baseline_heads.num_workers = 1
baseline_heads.pin_memory = True
baseline_heads.pretrained_weights = 'DEFAULT'
baseline_heads.frozen_layers = 0
baseline_heads.lr = 1e-3
baseline_heads.weight_decay = 1e-2
baseline_heads.epochs = 400

baseline_heads.transform = v2.Compose([
    v2.Resize(baseline_heads.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=baseline_heads.mean, std=baseline_heads.std)
])
baseline_heads.train_dataset_args = {
    'root': baseline_heads.root,
    'scene': baseline_heads.scene,
    'train': True,
    'transform': baseline_heads.transform
}
baseline_heads.test_dataset_args = {
    'root': baseline_heads.root,
    'scene': baseline_heads.scene,
    'train': False,
    'transform': baseline_heads.transform
}

# 7-Scenes Office

baseline_office = EasyDict()
baseline_office.dataset = seven_scenes['class_name']
baseline_office.root = seven_scenes['root']
baseline_office.scene = 'office'
baseline_office.resize = 256
baseline_office.mean = [0.4733, 0.4439, 0.4370]
baseline_office.std = [0.2586, 0.2613, 0.2535]
baseline_office.batch_size = 48
baseline_office.num_workers = 1
baseline_office.pin_memory = True
baseline_office.pretrained_weights = 'DEFAULT'
baseline_office.frozen_layers = 0
baseline_office.lr = 1e-3
baseline_office.weight_decay = 1e-2
baseline_office.epochs = 400

baseline_office.transform = v2.Compose([
    v2.Resize(baseline_office.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=baseline_office.mean, std=baseline_office.std)
])
baseline_office.train_dataset_args = {
    'root': baseline_office.root,
    'scene': baseline_office.scene,
    'train': True,
    'transform': baseline_office.transform
}
baseline_office.test_dataset_args = {
    'root': baseline_office.root,
    'scene': baseline_office.scene,
    'train': False,
    'transform': baseline_office.transform
}

# 7-Scenes Pumpkin

baseline_pumpkin = EasyDict()
baseline_pumpkin.dataset = seven_scenes['class_name']
baseline_pumpkin.root = seven_scenes['root']
baseline_pumpkin.scene = 'pumpkin'
baseline_pumpkin.resize = 256
baseline_pumpkin.mean = [0.5502, 0.4491, 0.4578]
baseline_pumpkin.std = [0.1961, 0.2158, 0.1800]
baseline_pumpkin.batch_size = 32
baseline_pumpkin.num_workers = 1
baseline_pumpkin.pin_memory = True
baseline_pumpkin.pretrained_weights = 'DEFAULT'
baseline_pumpkin.frozen_layers = 0
baseline_pumpkin.lr = 1e-3
baseline_pumpkin.weight_decay = 1e-2
baseline_pumpkin.epochs = 400

baseline_pumpkin.transform = v2.Compose([
    v2.Resize(baseline_pumpkin.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=baseline_pumpkin.mean, std=baseline_pumpkin.std)
])
baseline_pumpkin.train_dataset_args = {
    'root': baseline_pumpkin.root,
    'scene': baseline_pumpkin.scene,
    'train': True,
    'transform': baseline_pumpkin.transform
}
baseline_pumpkin.test_dataset_args = {
    'root': baseline_pumpkin.root,
    'scene': baseline_pumpkin.scene,
    'train': False,
    'transform': baseline_pumpkin.transform
}

# 7-Scenes Redkitchen

baseline_redkitchen = EasyDict()
baseline_redkitchen.dataset = seven_scenes['class_name']
baseline_redkitchen.root = seven_scenes['root']
baseline_redkitchen.scene = 'redkitchen'
baseline_redkitchen.resize = 256
baseline_redkitchen.mean = [0.5229, 0.4394, 0.4312]
baseline_redkitchen.std = [0.2149, 0.2484, 0.2329]
baseline_redkitchen.batch_size = 56
baseline_redkitchen.num_workers = 1
baseline_redkitchen.pin_memory = True
baseline_redkitchen.pretrained_weights = 'DEFAULT'
baseline_redkitchen.frozen_layers = 0
baseline_redkitchen.lr = 1e-3
baseline_redkitchen.weight_decay = 1e-2
baseline_redkitchen.epochs = 400

baseline_redkitchen.transform = v2.Compose([
    v2.Resize(baseline_redkitchen.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=baseline_redkitchen.mean, std=baseline_redkitchen.std)
])
baseline_redkitchen.train_dataset_args = {
    'root': baseline_redkitchen.root,
    'scene': baseline_redkitchen.scene,
    'train': True,
    'transform': baseline_redkitchen.transform
}
baseline_redkitchen.test_dataset_args = {
    'root': baseline_redkitchen.root,
    'scene': baseline_redkitchen.scene,
    'train': False,
    'transform': baseline_redkitchen.transform
}

# 7-Scenes Stairs

baseline_stairs = EasyDict()
baseline_stairs.dataset = seven_scenes['class_name']
baseline_stairs.root = seven_scenes['root']
baseline_stairs.scene = 'stairs'
baseline_stairs.resize = 256
baseline_stairs.mean = [0.4470, 0.4310, 0.4289]
baseline_stairs.std = [0.1759, 0.1575, 0.1046]
baseline_stairs.batch_size = 16
baseline_stairs.num_workers = 1
baseline_stairs.pin_memory = True
baseline_stairs.pretrained_weights = 'DEFAULT'
baseline_stairs.frozen_layers = 0
baseline_stairs.lr = 1e-3
baseline_stairs.weight_decay = 1e-2
baseline_stairs.epochs = 400

baseline_stairs.transform = v2.Compose([
    v2.Resize(baseline_stairs.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=baseline_stairs.mean, std=baseline_stairs.std)
])
baseline_stairs.train_dataset_args = {
    'root': baseline_stairs.root,
    'scene': baseline_stairs.scene,
    'train': True,
    'transform': baseline_stairs.transform
}
baseline_stairs.test_dataset_args = {
    'root': baseline_stairs.root,
    'scene': baseline_stairs.scene,
    'train': False,
    'transform': baseline_stairs.transform
}

# Cambridge Landmarks GreatCourt

baseline_greatcourt = EasyDict()
baseline_greatcourt.dataset = cambridge_landmarks['class_name']
baseline_greatcourt.root = cambridge_landmarks['root']
baseline_greatcourt.scene = 'GreatCourt'
baseline_greatcourt.resize = 256
baseline_greatcourt.mean = [0.4207, 0.4411, 0.3958]
baseline_greatcourt.std = [0.2716, 0.2744, 0.3204]
baseline_greatcourt.batch_size = 16
baseline_greatcourt.num_workers = 1
baseline_greatcourt.pin_memory = True
baseline_greatcourt.pretrained_weights = 'DEFAULT'
baseline_greatcourt.frozen_layers = 0
baseline_greatcourt.lr = 1e-3
baseline_greatcourt.weight_decay = 1e-2
baseline_greatcourt.epochs = 400

baseline_greatcourt.transform = v2.Compose([
    v2.Resize(baseline_greatcourt.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=baseline_greatcourt.mean, std=baseline_greatcourt.std)
])
baseline_greatcourt.train_dataset_args = {
    'root': baseline_greatcourt.root,
    'scene': baseline_greatcourt.scene,
    'train': True,
    'transform': baseline_greatcourt.transform
}
baseline_greatcourt.test_dataset_args = {
    'root': baseline_greatcourt.root,
    'scene': baseline_greatcourt.scene,
    'train': False,
    'transform': baseline_greatcourt.transform
}

# Cambridge Landmarks KingsCollege

baseline_kingscollege = EasyDict()
baseline_kingscollege.dataset = cambridge_landmarks['class_name']
baseline_kingscollege.root = cambridge_landmarks['root']
baseline_kingscollege.scene = 'KingsCollege'
baseline_kingscollege.resize = 256
baseline_kingscollege.mean = [0.4384, 0.4473, 0.4197]
baseline_kingscollege.std = [0.2811, 0.2823, 0.3091]
baseline_kingscollege.batch_size = 12
baseline_kingscollege.num_workers = 1
baseline_kingscollege.pin_memory = True
baseline_kingscollege.pretrained_weights = 'DEFAULT'
baseline_kingscollege.frozen_layers = 0
baseline_kingscollege.lr = 1e-3
baseline_kingscollege.weight_decay = 1e-2
baseline_kingscollege.epochs = 400

baseline_kingscollege.transform = v2.Compose([
    v2.Resize(baseline_kingscollege.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=baseline_kingscollege.mean, std=baseline_kingscollege.std)
])
baseline_kingscollege.train_dataset_args = {
    'root': baseline_kingscollege.root,
    'scene': baseline_kingscollege.scene,
    'train': True,
    'transform': baseline_kingscollege.transform
}
baseline_kingscollege.test_dataset_args = {
    'root': baseline_kingscollege.root,
    'scene': baseline_kingscollege.scene,
    'train': False,
    'transform': baseline_kingscollege.transform
}

# Cambridge Landmarks OldHospital

baseline_oldhospital = EasyDict()
baseline_oldhospital.dataset = cambridge_landmarks['class_name']
baseline_oldhospital.root = cambridge_landmarks['root']
baseline_oldhospital.scene = 'OldHospital'
baseline_oldhospital.resize = 256
baseline_oldhospital.mean = [0.4597, 0.4380, 0.3922]
baseline_oldhospital.std = [0.2753, 0.2686, 0.2681]
baseline_oldhospital.batch_size = 8
baseline_oldhospital.num_workers = 1
baseline_oldhospital.pin_memory = True
baseline_oldhospital.pretrained_weights = 'DEFAULT'
baseline_oldhospital.frozen_layers = 0
baseline_oldhospital.lr = 1e-3
baseline_oldhospital.weight_decay = 1e-2
baseline_oldhospital.epochs = 400

baseline_oldhospital.transform = v2.Compose([
    v2.Resize(baseline_oldhospital.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=baseline_oldhospital.mean, std=baseline_oldhospital.std)
])
baseline_oldhospital.train_dataset_args = {
    'root': baseline_oldhospital.root,
    'scene': baseline_oldhospital.scene,
    'train': True,
    'transform': baseline_oldhospital.transform
}
baseline_oldhospital.test_dataset_args = {
    'root': baseline_oldhospital.root,
    'scene': baseline_oldhospital.scene,
    'train': False,
    'transform': baseline_oldhospital.transform
}

# Cambridge Landmarks ShopFacade

baseline_shopfacade = EasyDict()
baseline_shopfacade.dataset = cambridge_landmarks['class_name']
baseline_shopfacade.root = cambridge_landmarks['root']
baseline_shopfacade.scene = 'ShopFacade'
baseline_shopfacade.resize = 256
baseline_shopfacade.mean = [0.4333, 0.4342, 0.4101]
baseline_shopfacade.std = [0.2421, 0.2441, 0.2373]
baseline_shopfacade.batch_size = 2
baseline_shopfacade.num_workers = 1
baseline_shopfacade.pin_memory = True
baseline_shopfacade.pretrained_weights = 'DEFAULT'
baseline_shopfacade.frozen_layers = 0
baseline_shopfacade.lr = 1e-3
baseline_shopfacade.weight_decay = 1e-2
baseline_shopfacade.epochs = 400

baseline_shopfacade.transform = v2.Compose([
    v2.Resize(baseline_shopfacade.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=baseline_shopfacade.mean, std=baseline_shopfacade.std)
])
baseline_shopfacade.train_dataset_args = {
    'root': baseline_shopfacade.root,
    'scene': baseline_shopfacade.scene,
    'train': True,
    'transform': baseline_shopfacade.transform
}
baseline_shopfacade.test_dataset_args = {
    'root': baseline_shopfacade.root,
    'scene': baseline_shopfacade.scene,
    'train': False,
    'transform': baseline_shopfacade.transform
}

# Cambridge Landmarks StMarysChurch

baseline_stmaryschurch = EasyDict()
baseline_stmaryschurch.dataset = cambridge_landmarks['class_name']
baseline_stmaryschurch.root = cambridge_landmarks['root']
baseline_stmaryschurch.scene = 'StMarysChurch'
baseline_stmaryschurch.resize = 256
baseline_stmaryschurch.mean = [0.4411, 0.4364, 0.4077]
baseline_stmaryschurch.std = [0.2698, 0.2693, 0.2762]
baseline_stmaryschurch.batch_size = 16
baseline_stmaryschurch.num_workers = 1
baseline_stmaryschurch.pin_memory = True
baseline_stmaryschurch.pretrained_weights = 'DEFAULT'
baseline_stmaryschurch.frozen_layers = 0
baseline_stmaryschurch.lr = 1e-3
baseline_stmaryschurch.weight_decay = 1e-2
baseline_stmaryschurch.epochs = 400

baseline_stmaryschurch.transform = v2.Compose([
    v2.Resize(baseline_stmaryschurch.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=baseline_stmaryschurch.mean, std=baseline_stmaryschurch.std)
])
baseline_stmaryschurch.train_dataset_args = {
    'root': baseline_stmaryschurch.root,
    'scene': baseline_stmaryschurch.scene,
    'train': True,
    'transform': baseline_stmaryschurch.transform
}
baseline_stmaryschurch.test_dataset_args = {
    'root': baseline_stmaryschurch.root,
    'scene': baseline_stmaryschurch.scene,
    'train': False,
    'transform': baseline_stmaryschurch.transform
}

# Cambridge Landmarks Street

baseline_street = EasyDict()
baseline_street.dataset = cambridge_landmarks['class_name']
baseline_street.root = cambridge_landmarks['root']
baseline_street.scene = 'Street'
baseline_street.resize = 256
baseline_street.mean = [0.4027, 0.4035, 0.3815]
baseline_street.std = [0.2683, 0.2640, 0.2654]
baseline_street.batch_size = 32
baseline_street.num_workers = 1
baseline_street.pin_memory = True
baseline_street.pretrained_weights = 'DEFAULT'
baseline_street.frozen_layers = 0
baseline_street.lr = 1e-3
baseline_street.weight_decay = 1e-2
baseline_street.epochs = 400

baseline_street.transform = v2.Compose([
    v2.Resize(baseline_street.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=baseline_street.mean, std=baseline_street.std)
])
baseline_street.train_dataset_args = {
    'root': baseline_street.root,
    'scene': baseline_street.scene,
    'train': True,
    'transform': baseline_street.transform
}
baseline_street.test_dataset_args = {
    'root': baseline_street.root,
    'scene': baseline_street.scene,
    'train': False,
    'transform': baseline_street.transform
}

"""Population Based Training (PBT).

Configs:
    dataset (str): The class name of the dataset in datasets.py.
    root (str): The root directory of the dataset.
    scene (str): The scene in the dataset.
    resize (int): Resize the short edge of image to the given number.
    mean (list): RGB mean of training images.
    std (list): RGB standard deviation of training images.
    val_batch_size (int): Batch size for validation.
    num_workers (int): How many subprocesses to use for data loading.
    pin_memory (bool): If True, the data loader will copy Tensors into CUDA pinned memory before returning them.
    pretrained_weights (Weights, str): Pretrained weights for the model.
    epochs (int): Training epochs.
    resources (dict): Set how many CPUs and GPUs are available for each trial.
    num_samples (int): The number of trials.
    checkpoint_num_to_keep (int): The number of checkpoints to keep on disk.
    checkpoint_interval (float): Number of epochs between checkpoints.
    pbt_args (dict): {
        'time_attr' (str): Time unit attribute. Here 1 training_iteration = 1 epoch,
        'metric' (str): Objective value attribute,
        'mode' (str): One of {min, max}. Determines whether objective is minimizing or maximizing the metric attribute,
        'perturbation_interval' (float): Models will be considered for perturbation at this interval of the time attribute,
        'hyperparam_mutations' (dict): Hyperparameter search space,
        'quantile_fraction' (float): Quantile of fraction. Parameters are transferred from the top fraction of trials to the bottom fraction,
        'resample_probability' (float): The probability of resampling from the hyperparameter space when applying mutation,
        'perturbation_factors' (tuple): Scaling factors to choose between when mutating a continuous hyperparameter.
    }
"""

# 7-Scenes Chess

pbt_chess = EasyDict()
pbt_chess.dataset = seven_scenes['class_name']
pbt_chess.root = seven_scenes['root']
pbt_chess.scene = 'chess'
pbt_chess.resize = 256
pbt_chess.mean = [0.5008, 0.4412, 0.4457]
pbt_chess.std = [0.2034, 0.2243, 0.2128]
pbt_chess.val_batch_size = 64
pbt_chess.num_workers = 8
pbt_chess.pin_memory = True
pbt_chess.pretrained_weights = 'DEFAULT'
pbt_chess.epochs = 400
pbt_chess.resources = {'cpu': 10, 'gpu': 1}
pbt_chess.num_samples = 20
pbt_chess.checkpoint_num_to_keep = 2
pbt_chess.checkpoint_interval = 20
pbt_chess.pbt_args = {
   'time_attr': 'training_iteration',
   'metric': 'position_error',
   'mode': 'min',
   'perturbation_interval': pbt_chess.checkpoint_interval,
   'hyperparam_mutations': {
       'batch_size': [2, 4, 8, 16, 32, 64],
       'frozen_layers': [0, 1, 2, 3, 4, 5, 6, 7],
       'lr': tune.loguniform(1e-5, 1e-1),
       'weight_decay': tune.uniform(1e-4, 1e0)
   },
   'quantile_fraction': 0.25,
   'resample_probability': 0.25,
   'perturbation_factors': (1.2, 0.8)
}

pbt_chess.transform = v2.Compose([
    v2.Resize(pbt_chess.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=pbt_chess.mean, std=pbt_chess.std)
])
pbt_chess.train_dataset_args = {
    'root': pbt_chess.root,
    'scene': pbt_chess.scene,
    'train': True,
    'transform': pbt_chess.transform
}
pbt_chess.test_dataset_args = {
    'root': pbt_chess.root,
    'scene': pbt_chess.scene,
    'train': False,
    'transform': pbt_chess.transform
}

# 7-Scenes Fire

pbt_fire = EasyDict()
pbt_fire.dataset = seven_scenes['class_name']
pbt_fire.root = seven_scenes['root']
pbt_fire.scene = 'fire'
pbt_fire.resize = 256
pbt_fire.mean = [0.5220, 0.4618, 0.4210]
pbt_fire.std = [0.2314, 0.2379, 0.2261]
pbt_fire.val_batch_size = 64
pbt_fire.num_workers = 8
pbt_fire.pin_memory = True
pbt_fire.pretrained_weights = 'DEFAULT'
pbt_fire.epochs = 400
pbt_fire.resources = {'cpu': 10, 'gpu': 1}
pbt_fire.num_samples = 20
pbt_fire.checkpoint_num_to_keep = 2
pbt_fire.checkpoint_interval = 20
pbt_fire.pbt_args = {
   'time_attr': 'training_iteration',
   'metric': 'position_error',
   'mode': 'min',
   'perturbation_interval': pbt_fire.checkpoint_interval,
   'hyperparam_mutations': {
       'batch_size': [2, 4, 8, 16, 32, 64],
       'frozen_layers': [0, 1, 2, 3, 4, 5, 6, 7],
       'lr': tune.loguniform(1e-5, 1e-1),
       'weight_decay': tune.uniform(1e-4, 1e0)
   },
   'quantile_fraction': 0.25,
   'resample_probability': 0.25,
   'perturbation_factors': (1.2, 0.8)
}

pbt_fire.transform = v2.Compose([
    v2.Resize(pbt_fire.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=pbt_fire.mean, std=pbt_fire.std)
])
pbt_fire.train_dataset_args = {
    'root': pbt_fire.root,
    'scene': pbt_fire.scene,
    'train': True,
    'transform': pbt_fire.transform
}
pbt_fire.test_dataset_args = {
    'root': pbt_fire.root,
    'scene': pbt_fire.scene,
    'train': False,
    'transform': pbt_fire.transform
}

# 7-Scenes Heads

pbt_heads = EasyDict()
pbt_heads.dataset = seven_scenes['class_name']
pbt_heads.root = seven_scenes['root']
pbt_heads.scene = 'heads'
pbt_heads.resize = 256
pbt_heads.mean = [0.4566, 0.4499, 0.4581]
pbt_heads.std = [0.2743, 0.2720, 0.2618]
pbt_heads.val_batch_size = 64
pbt_heads.num_workers = 8
pbt_heads.pin_memory = True
pbt_heads.pretrained_weights = 'DEFAULT'
pbt_heads.epochs = 400
pbt_heads.resources = {'cpu': 10, 'gpu': 1}
pbt_heads.num_samples = 20
pbt_heads.checkpoint_num_to_keep = 2
pbt_heads.checkpoint_interval = 20
pbt_heads.pbt_args = {
   'time_attr': 'training_iteration',
   'metric': 'position_error',
   'mode': 'min',
   'perturbation_interval': pbt_heads.checkpoint_interval,
   'hyperparam_mutations': {
       'batch_size': [2, 4, 8, 16, 32, 64],
       'frozen_layers': [0, 1, 2, 3, 4, 5, 6, 7],
       'lr': tune.loguniform(1e-5, 1e-1),
       'weight_decay': tune.uniform(1e-4, 1e0)
   },
   'quantile_fraction': 0.25,
   'resample_probability': 0.25,
   'perturbation_factors': (1.2, 0.8)
}

pbt_heads.transform = v2.Compose([
    v2.Resize(pbt_heads.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=pbt_heads.mean, std=pbt_heads.std)
])
pbt_heads.train_dataset_args = {
    'root': pbt_heads.root,
    'scene': pbt_heads.scene,
    'train': True,
    'transform': pbt_heads.transform
}
pbt_heads.test_dataset_args = {
    'root': pbt_heads.root,
    'scene': pbt_heads.scene,
    'train': False,
    'transform': pbt_heads.transform
}

# 7-Scenes Office

pbt_office = EasyDict()
pbt_office.dataset = seven_scenes['class_name']
pbt_office.root = seven_scenes['root']
pbt_office.scene = 'office'
pbt_office.resize = 256
pbt_office.mean = [0.4733, 0.4439, 0.4370]
pbt_office.std = [0.2586, 0.2613, 0.2535]
pbt_office.val_batch_size = 64
pbt_office.num_workers = 8
pbt_office.pin_memory = True
pbt_office.pretrained_weights = 'DEFAULT'
pbt_office.epochs = 400
pbt_office.resources = {'cpu': 10, 'gpu': 1}
pbt_office.num_samples = 20
pbt_office.checkpoint_num_to_keep = 2
pbt_office.checkpoint_interval = 20
pbt_office.pbt_args = {
   'time_attr': 'training_iteration',
   'metric': 'position_error',
   'mode': 'min',
   'perturbation_interval': pbt_office.checkpoint_interval,
   'hyperparam_mutations': {
       'batch_size': [2, 4, 8, 16, 32, 64],
       'frozen_layers': [0, 1, 2, 3, 4, 5, 6, 7],
       'lr': tune.loguniform(1e-5, 1e-1),
       'weight_decay': tune.uniform(1e-4, 1e0)
   },
   'quantile_fraction': 0.25,
   'resample_probability': 0.25,
   'perturbation_factors': (1.2, 0.8)
}

pbt_office.transform = v2.Compose([
    v2.Resize(pbt_office.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=pbt_office.mean, std=pbt_office.std)
])
pbt_office.train_dataset_args = {
    'root': pbt_office.root,
    'scene': pbt_office.scene,
    'train': True,
    'transform': pbt_office.transform
}
pbt_office.test_dataset_args = {
    'root': pbt_office.root,
    'scene': pbt_office.scene,
    'train': False,
    'transform': pbt_office.transform
}

# 7-Scenes Pumpkin

pbt_pumpkin = EasyDict()
pbt_pumpkin.dataset = seven_scenes['class_name']
pbt_pumpkin.root = seven_scenes['root']
pbt_pumpkin.scene = 'pumpkin'
pbt_pumpkin.resize = 256
pbt_pumpkin.mean = [0.5502, 0.4491, 0.4578]
pbt_pumpkin.std = [0.1961, 0.2158, 0.1800]
pbt_pumpkin.val_batch_size = 64
pbt_pumpkin.num_workers = 8
pbt_pumpkin.pin_memory = True
pbt_pumpkin.pretrained_weights = 'DEFAULT'
pbt_pumpkin.epochs = 400
pbt_pumpkin.resources = {'cpu': 10, 'gpu': 1}
pbt_pumpkin.num_samples = 20
pbt_pumpkin.checkpoint_num_to_keep = 2
pbt_pumpkin.checkpoint_interval = 20
pbt_pumpkin.pbt_args = {
   'time_attr': 'training_iteration',
   'metric': 'position_error',
   'mode': 'min',
   'perturbation_interval': pbt_pumpkin.checkpoint_interval,
   'hyperparam_mutations': {
       'batch_size': [2, 4, 8, 16, 32, 64],
       'frozen_layers': [0, 1, 2, 3, 4, 5, 6, 7],
       'lr': tune.loguniform(1e-5, 1e-1),
       'weight_decay': tune.uniform(1e-4, 1e0)
   },
   'quantile_fraction': 0.25,
   'resample_probability': 0.25,
   'perturbation_factors': (1.2, 0.8)
}

pbt_pumpkin.transform = v2.Compose([
    v2.Resize(pbt_pumpkin.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=pbt_pumpkin.mean, std=pbt_pumpkin.std)
])
pbt_pumpkin.train_dataset_args = {
    'root': pbt_pumpkin.root,
    'scene': pbt_pumpkin.scene,
    'train': True,
    'transform': pbt_pumpkin.transform
}
pbt_pumpkin.test_dataset_args = {
    'root': pbt_pumpkin.root,
    'scene': pbt_pumpkin.scene,
    'train': False,
    'transform': pbt_pumpkin.transform
}

# 7-Scenes Redkitchen

pbt_redkitchen = EasyDict()
pbt_redkitchen.dataset = seven_scenes['class_name']
pbt_redkitchen.root = seven_scenes['root']
pbt_redkitchen.scene = 'redkitchen'
pbt_redkitchen.resize = 256
pbt_redkitchen.mean = [0.5229, 0.4394, 0.4312]
pbt_redkitchen.std = [0.2149, 0.2484, 0.2329]
pbt_redkitchen.val_batch_size = 64
pbt_redkitchen.num_workers = 8
pbt_redkitchen.pin_memory = True
pbt_redkitchen.pretrained_weights = 'DEFAULT'
pbt_redkitchen.epochs = 400
pbt_redkitchen.resources = {'cpu': 10, 'gpu': 1}
pbt_redkitchen.num_samples = 20
pbt_redkitchen.checkpoint_num_to_keep = 2
pbt_redkitchen.checkpoint_interval = 20
pbt_redkitchen.pbt_args = {
   'time_attr': 'training_iteration',
   'metric': 'position_error',
   'mode': 'min',
   'perturbation_interval': pbt_redkitchen.checkpoint_interval,
   'hyperparam_mutations': {
       'batch_size': [2, 4, 8, 16, 32, 64],
       'frozen_layers': [0, 1, 2, 3, 4, 5, 6, 7],
       'lr': tune.loguniform(1e-5, 1e-1),
       'weight_decay': tune.uniform(1e-4, 1e0)
   },
   'quantile_fraction': 0.25,
   'resample_probability': 0.25,
   'perturbation_factors': (1.2, 0.8)
}

pbt_redkitchen.transform = v2.Compose([
    v2.Resize(pbt_redkitchen.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=pbt_redkitchen.mean, std=pbt_redkitchen.std)
])
pbt_redkitchen.train_dataset_args = {
    'root': pbt_redkitchen.root,
    'scene': pbt_redkitchen.scene,
    'train': True,
    'transform': pbt_redkitchen.transform
}
pbt_redkitchen.test_dataset_args = {
    'root': pbt_redkitchen.root,
    'scene': pbt_redkitchen.scene,
    'train': False,
    'transform': pbt_redkitchen.transform
}

# 7-Scenes Stairs

pbt_stairs = EasyDict()
pbt_stairs.dataset = seven_scenes['class_name']
pbt_stairs.root = seven_scenes['root']
pbt_stairs.scene = 'stairs'
pbt_stairs.resize = 256
pbt_stairs.mean = [0.4470, 0.4310, 0.4289]
pbt_stairs.std = [0.1759, 0.1575, 0.1046]
pbt_stairs.val_batch_size = 64
pbt_stairs.num_workers = 8
pbt_stairs.pin_memory = True
pbt_stairs.pretrained_weights = 'DEFAULT'
pbt_stairs.epochs = 400
pbt_stairs.resources = {'cpu': 10, 'gpu': 1}
pbt_stairs.num_samples = 20
pbt_stairs.checkpoint_num_to_keep = 2
pbt_stairs.checkpoint_interval = 20
pbt_stairs.pbt_args = {
   'time_attr': 'training_iteration',
   'metric': 'position_error',
   'mode': 'min',
   'perturbation_interval': pbt_stairs.checkpoint_interval,
   'hyperparam_mutations': {
       'batch_size': [2, 4, 8, 16, 32, 64],
       'frozen_layers': [0, 1, 2, 3, 4, 5, 6, 7],
       'lr': tune.loguniform(1e-5, 1e-1),
       'weight_decay': tune.uniform(1e-4, 1e0)
   },
   'quantile_fraction': 0.25,
   'resample_probability': 0.25,
   'perturbation_factors': (1.2, 0.8)
}

pbt_stairs.transform = v2.Compose([
    v2.Resize(pbt_stairs.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=pbt_stairs.mean, std=pbt_stairs.std)
])
pbt_stairs.train_dataset_args = {
    'root': pbt_stairs.root,
    'scene': pbt_stairs.scene,
    'train': True,
    'transform': pbt_stairs.transform
}
pbt_stairs.test_dataset_args = {
    'root': pbt_stairs.root,
    'scene': pbt_stairs.scene,
    'train': False,
    'transform': pbt_stairs.transform
}

# Cambridge Landmarks GreatCourt

pbt_greatcourt = EasyDict()
pbt_greatcourt.dataset = cambridge_landmarks['class_name']
pbt_greatcourt.root = cambridge_landmarks['root']
pbt_greatcourt.scene = 'GreatCourt'
pbt_greatcourt.resize = 256
pbt_greatcourt.mean = [0.4207, 0.4411, 0.3958]
pbt_greatcourt.std = [0.2716, 0.2744, 0.3204]
pbt_greatcourt.val_batch_size = 16
pbt_greatcourt.num_workers = 8
pbt_greatcourt.pin_memory = True
pbt_greatcourt.pretrained_weights = 'DEFAULT'
pbt_greatcourt.epochs = 400
pbt_greatcourt.resources = {'cpu': 10, 'gpu': 1}
pbt_greatcourt.num_samples = 20
pbt_greatcourt.checkpoint_num_to_keep = 2
pbt_greatcourt.checkpoint_interval = 20
pbt_greatcourt.pbt_args = {
   'time_attr': 'training_iteration',
   'metric': 'position_error',
   'mode': 'min',
   'perturbation_interval': pbt_greatcourt.checkpoint_interval,
   'hyperparam_mutations': {
       'batch_size': [2, 4, 8, 16, 32],
       'frozen_layers': [0, 1, 2, 3, 4, 5, 6, 7],
       'lr': tune.loguniform(1e-5, 1e-1),
       'weight_decay': tune.uniform(1e-4, 1e0)
   },
   'quantile_fraction': 0.25,
   'resample_probability': 0.25,
   'perturbation_factors': (1.2, 0.8)
}

pbt_greatcourt.transform = v2.Compose([
    v2.Resize(pbt_greatcourt.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=pbt_greatcourt.mean, std=pbt_greatcourt.std)
])
pbt_greatcourt.train_dataset_args = {
    'root': pbt_greatcourt.root,
    'scene': pbt_greatcourt.scene,
    'train': True,
    'transform': pbt_greatcourt.transform
}
pbt_greatcourt.test_dataset_args = {
    'root': pbt_greatcourt.root,
    'scene': pbt_greatcourt.scene,
    'train': False,
    'transform': pbt_greatcourt.transform
}

# Cambridge Landmarks KingsCollege

pbt_kingscollege = EasyDict()
pbt_kingscollege.dataset = cambridge_landmarks['class_name']
pbt_kingscollege.root = cambridge_landmarks['root']
pbt_kingscollege.scene = 'KingsCollege'
pbt_kingscollege.resize = 256
pbt_kingscollege.mean = [0.4384, 0.4473, 0.4197]
pbt_kingscollege.std = [0.2811, 0.2823, 0.3091]
pbt_kingscollege.val_batch_size = 16
pbt_kingscollege.num_workers = 8
pbt_kingscollege.pin_memory = True
pbt_kingscollege.pretrained_weights = 'DEFAULT'
pbt_kingscollege.epochs = 400
pbt_kingscollege.resources = {'cpu': 10, 'gpu': 1}
pbt_kingscollege.num_samples = 20
pbt_kingscollege.checkpoint_num_to_keep = 2
pbt_kingscollege.checkpoint_interval = 20
pbt_kingscollege.pbt_args = {
   'time_attr': 'training_iteration',
   'metric': 'position_error',
   'mode': 'min',
   'perturbation_interval': pbt_kingscollege.checkpoint_interval,
   'hyperparam_mutations': {
       'batch_size': [2, 4, 8, 16, 32],
       'frozen_layers': [0, 1, 2, 3, 4, 5, 6, 7],
       'lr': tune.loguniform(1e-5, 1e-1),
       'weight_decay': tune.uniform(1e-4, 1e0)
   },
   'quantile_fraction': 0.25,
   'resample_probability': 0.25,
   'perturbation_factors': (1.2, 0.8)
}

pbt_kingscollege.transform = v2.Compose([
    v2.Resize(pbt_kingscollege.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=pbt_kingscollege.mean, std=pbt_kingscollege.std)
])
pbt_kingscollege.train_dataset_args = {
    'root': pbt_kingscollege.root,
    'scene': pbt_kingscollege.scene,
    'train': True,
    'transform': pbt_kingscollege.transform
}
pbt_kingscollege.test_dataset_args = {
    'root': pbt_kingscollege.root,
    'scene': pbt_kingscollege.scene,
    'train': False,
    'transform': pbt_kingscollege.transform
}

# Cambridge Landmarks OldHospital

pbt_oldhospital = EasyDict()
pbt_oldhospital.dataset = cambridge_landmarks['class_name']
pbt_oldhospital.root = cambridge_landmarks['root']
pbt_oldhospital.scene = 'OldHospital'
pbt_oldhospital.resize = 256
pbt_oldhospital.mean = [0.4597, 0.4380, 0.3922]
pbt_oldhospital.std = [0.2753, 0.2686, 0.2681]
pbt_oldhospital.val_batch_size = 16
pbt_oldhospital.num_workers = 8
pbt_oldhospital.pin_memory = True
pbt_oldhospital.pretrained_weights = 'DEFAULT'
pbt_oldhospital.epochs = 400
pbt_oldhospital.resources = {'cpu': 10, 'gpu': 1}
pbt_oldhospital.num_samples = 20
pbt_oldhospital.checkpoint_num_to_keep = 2
pbt_oldhospital.checkpoint_interval = 20
pbt_oldhospital.pbt_args = {
   'time_attr': 'training_iteration',
   'metric': 'position_error',
   'mode': 'min',
   'perturbation_interval': pbt_oldhospital.checkpoint_interval,
   'hyperparam_mutations': {
       'batch_size': [2, 4, 8, 16, 32],
       'frozen_layers': [0, 1, 2, 3, 4, 5, 6, 7],
       'lr': tune.loguniform(1e-5, 1e-1),
       'weight_decay': tune.uniform(1e-4, 1e0)
   },
   'quantile_fraction': 0.25,
   'resample_probability': 0.25,
   'perturbation_factors': (1.2, 0.8)
}

pbt_oldhospital.transform = v2.Compose([
    v2.Resize(pbt_oldhospital.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=pbt_oldhospital.mean, std=pbt_oldhospital.std)
])
pbt_oldhospital.train_dataset_args = {
    'root': pbt_oldhospital.root,
    'scene': pbt_oldhospital.scene,
    'train': True,
    'transform': pbt_oldhospital.transform
}
pbt_oldhospital.test_dataset_args = {
    'root': pbt_oldhospital.root,
    'scene': pbt_oldhospital.scene,
    'train': False,
    'transform': pbt_oldhospital.transform
}

# Cambridge Landmarks ShopFacade

pbt_shopfacade = EasyDict()
pbt_shopfacade.dataset = cambridge_landmarks['class_name']
pbt_shopfacade.root = cambridge_landmarks['root']
pbt_shopfacade.scene = 'ShopFacade'
pbt_shopfacade.resize = 256
pbt_shopfacade.mean = [0.4333, 0.4342, 0.4101]
pbt_shopfacade.std = [0.2421, 0.2441, 0.2373]
pbt_shopfacade.val_batch_size = 16
pbt_shopfacade.num_workers = 8
pbt_shopfacade.pin_memory = True
pbt_shopfacade.pretrained_weights = 'DEFAULT'
pbt_shopfacade.epochs = 400
pbt_shopfacade.resources = {'cpu': 10, 'gpu': 1}
pbt_shopfacade.num_samples = 20
pbt_shopfacade.checkpoint_num_to_keep = 2
pbt_shopfacade.checkpoint_interval = 20
pbt_shopfacade.pbt_args = {
   'time_attr': 'training_iteration',
   'metric': 'position_error',
   'mode': 'min',
   'perturbation_interval': pbt_shopfacade.checkpoint_interval,
   'hyperparam_mutations': {
       'batch_size': [2, 4, 8, 16, 32],
       'frozen_layers': [0, 1, 2, 3, 4, 5, 6, 7],
       'lr': tune.loguniform(1e-5, 1e-1),
       'weight_decay': tune.uniform(1e-4, 1e0)
   },
   'quantile_fraction': 0.25,
   'resample_probability': 0.25,
   'perturbation_factors': (1.2, 0.8)
}

pbt_shopfacade.transform = v2.Compose([
    v2.Resize(pbt_shopfacade.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=pbt_shopfacade.mean, std=pbt_shopfacade.std)
])
pbt_shopfacade.train_dataset_args = {
    'root': pbt_shopfacade.root,
    'scene': pbt_shopfacade.scene,
    'train': True,
    'transform': pbt_shopfacade.transform
}
pbt_shopfacade.test_dataset_args = {
    'root': pbt_shopfacade.root,
    'scene': pbt_shopfacade.scene,
    'train': False,
    'transform': pbt_shopfacade.transform
}

# Cambridge Landmarks StMarysChurch

pbt_stmaryschurch = EasyDict()
pbt_stmaryschurch.dataset = cambridge_landmarks['class_name']
pbt_stmaryschurch.root = cambridge_landmarks['root']
pbt_stmaryschurch.scene = 'StMarysChurch'
pbt_stmaryschurch.resize = 256
pbt_stmaryschurch.mean = [0.4411, 0.4364, 0.4077]
pbt_stmaryschurch.std = [0.2698, 0.2693, 0.2762]
pbt_stmaryschurch.val_batch_size = 16
pbt_stmaryschurch.num_workers = 8
pbt_stmaryschurch.pin_memory = True
pbt_stmaryschurch.pretrained_weights = 'DEFAULT'
pbt_stmaryschurch.epochs = 400
pbt_stmaryschurch.resources = {'cpu': 10, 'gpu': 1}
pbt_stmaryschurch.num_samples = 20
pbt_stmaryschurch.checkpoint_num_to_keep = 2
pbt_stmaryschurch.checkpoint_interval = 20
pbt_stmaryschurch.pbt_args = {
   'time_attr': 'training_iteration',
   'metric': 'position_error',
   'mode': 'min',
   'perturbation_interval': pbt_stmaryschurch.checkpoint_interval,
   'hyperparam_mutations': {
       'batch_size': [2, 4, 8, 16, 32],
       'frozen_layers': [0, 1, 2, 3, 4, 5, 6, 7],
       'lr': tune.loguniform(1e-5, 1e-1),
       'weight_decay': tune.uniform(1e-4, 1e0)
   },
   'quantile_fraction': 0.25,
   'resample_probability': 0.25,
   'perturbation_factors': (1.2, 0.8)
}

pbt_stmaryschurch.transform = v2.Compose([
    v2.Resize(pbt_stmaryschurch.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=pbt_stmaryschurch.mean, std=pbt_stmaryschurch.std)
])
pbt_stmaryschurch.train_dataset_args = {
    'root': pbt_stmaryschurch.root,
    'scene': pbt_stmaryschurch.scene,
    'train': True,
    'transform': pbt_stmaryschurch.transform
}
pbt_stmaryschurch.test_dataset_args = {
    'root': pbt_stmaryschurch.root,
    'scene': pbt_stmaryschurch.scene,
    'train': False,
    'transform': pbt_stmaryschurch.transform
}

# Cambridge Landmarks Street

pbt_street = EasyDict()
pbt_street.dataset = cambridge_landmarks['class_name']
pbt_street.root = cambridge_landmarks['root']
pbt_street.scene = 'Street'
pbt_street.resize = 256
pbt_street.mean = [0.4027, 0.4035, 0.3815]
pbt_street.std = [0.2683, 0.2640, 0.2654]
pbt_street.val_batch_size = 16
pbt_street.num_workers = 8
pbt_street.pin_memory = True
pbt_street.pretrained_weights = 'DEFAULT'
pbt_street.epochs = 400
pbt_street.resources = {'cpu': 10, 'gpu': 1}
pbt_street.num_samples = 20
pbt_street.checkpoint_num_to_keep = 2
pbt_street.checkpoint_interval = 20
pbt_street.pbt_args = {
   'time_attr': 'training_iteration',
   'metric': 'position_error',
   'mode': 'min',
   'perturbation_interval': pbt_street.checkpoint_interval,
   'hyperparam_mutations': {
       'batch_size': [2, 4, 8, 16, 32],
       'frozen_layers': [0, 1, 2, 3, 4, 5, 6, 7],
       'lr': tune.loguniform(1e-5, 1e-1),
       'weight_decay': tune.uniform(1e-4, 1e0)
   },
   'quantile_fraction': 0.25,
   'resample_probability': 0.25,
   'perturbation_factors': (1.2, 0.8)
}

pbt_street.transform = v2.Compose([
    v2.Resize(pbt_street.resize, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=pbt_street.mean, std=pbt_street.std)
])
pbt_street.train_dataset_args = {
    'root': pbt_street.root,
    'scene': pbt_street.scene,
    'train': True,
    'transform': pbt_street.transform
}
pbt_street.test_dataset_args = {
    'root': pbt_street.root,
    'scene': pbt_street.scene,
    'train': False,
    'transform': pbt_street.transform
}
