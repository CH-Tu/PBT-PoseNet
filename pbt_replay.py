import argparse
import importlib
import os
import pickle
import json
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import torch
from torch import optim
from torch.utils.data import DataLoader
from ray import tune
from ray.tune.schedulers import PopulationBasedTrainingReplay

from modules.criterion import PoseLoss
from modules.model import PoseNet
from modules import utils

matplotlib.use('agg')

class Trainable(tune.Trainable):
    """Ray Tune Class API.

    Attributes:
        trainloader (torch.utils.data.DataLoader): Training dataLoader.
        posenet (torch.nn.Module): PoseNet.
        criterion (torch.nn.Module): Loss function.
        optimizer (torch.optim.Optimizer): Optimizer.
        loss_history (list): Loss history.
        error_history (list): Error history.
        _cfg (easydict.EasyDict): Tuning configuration.
        _device (torch.device): The device on which tensor will be allocated.
    """

    def setup(self, hyperparams, trainset, cfg):
        """Training initialization.

        Args:
            hyperparams (dict): Hyperparameters.
            trainset (torch.utils.data.Dataset): Training dataset.
            cfg (easydict.EasyDict): Tuning configuration.
        """
        self._cfg = cfg
        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Load training data

        trainloader = DataLoader(trainset, batch_size=hyperparams['batch_size'], shuffle=True,
                                 num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
                                 drop_last=True)
        self.trainloader = trainloader

        # Load model

        posenet = PoseNet(weights=cfg.pretrained_weights)
        posenet.freeze_weights(frozen_layers=hyperparams['frozen_layers'])
        posenet.to(self._device)
        self.posenet = posenet

        # Training settings

        criterion = PoseLoss()
        criterion.to(self._device)
        params = list(posenet.parameters()) + list(criterion.parameters())
        optimizer = optim.AdamW(params, lr=hyperparams['lr'], weight_decay=hyperparams['weight_decay'])
        self.criterion = criterion
        self.optimizer = optimizer
        self.loss_history = []
        self.error_history = []

    def load_checkpoint(self, checkpoint_dir):
        """Load checkpoint.

        Args:
            checkpoint_dir (str): The path of checkpoint directory.
        """
        hyperparams = self.get_config()
        checkpoint = torch.load(os.path.join(checkpoint_dir, 'checkpoint.pt'))
        self.posenet.load_state_dict(checkpoint['model'])
        self.criterion.load_state_dict(checkpoint['criterion'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = hyperparams['lr']
            param_group['weight_decay'] = hyperparams['weight_decay']
        self.loss_history = checkpoint['loss_history']
        self.error_history = checkpoint['error_history']

    def step(self):
        """Training.

        Returns:
            {'loss' (float): Loss,
             'pme' (float): Position median error,
             'ome' (float): Orientation median error.}
        """

        # Start training

        for data in self.trainloader:
            inputs = data['image'].to(self._device)
            poses = data['pose'].to(self._device)

            # Train

            self.optimizer.zero_grad()
            outputs = self.posenet(inputs)
            loss = self.criterion(outputs, poses)
            loss.backward()
            self.optimizer.step()

            # Calculate training errors

            with torch.no_grad():
                position_errors, orientation_errors = utils.cal_pose_error(outputs, poses)
                pme, ome = position_errors.median(), orientation_errors.median()

            # Record history

            self.loss_history.append(loss.item())
            self.error_history.append([pme.item(), ome.item()])

        return {'loss': loss.item(), 'pme': pme.item(), 'ome': ome.item()}

    def save_checkpoint(self, checkpoint_dir):
        """Save checkpoint.

        Args:
            checkpoint_dir (str): The path of checkpoint directory.

        Returns:
            checkpoint_dir (str): The path of checkpoint directory, which is same as the argument.
        """
        torch.save({
            'model': self.posenet.state_dict(),
            'criterion': self.criterion.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'loss_history': self.loss_history,
            'error_history': self.error_history
        }, os.path.join(checkpoint_dir, 'checkpoint.pt'))
        return checkpoint_dir

def main():
    """
    Args:
        config (str): The configuration name in config.py.
        output_name (str): The name for output files.
        policy_txt (str): Policy .txt file.
    """

    # Import configuration

    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', help='the configuration name in config.py',
                        metavar='str', required=True)
    parser.add_argument('-o', '--output_name', help='the name for output files',
                        metavar='str', required=True)
    parser.add_argument('-p', '--policy_txt', help='policy .txt file.',
                        metavar='str', required=True)
    args = parser.parse_args()
    configs = importlib.import_module('modules.configs')
    cfg = getattr(configs, args.config)
    output_name = args.output_name
    policy_txt = args.policy_txt

    # Load training dataset

    datasets = importlib.import_module('modules.datasets')
    Dataset = getattr(datasets, cfg.dataset)
    trainset = Dataset(**cfg.train_dataset_args)

    # PBT Replay

    trainable = tune.with_parameters(Trainable, trainset=trainset, cfg=cfg)
    trainable = tune.with_resources(trainable, cfg.resources)
    replay = PopulationBasedTrainingReplay(policy_txt)
    tuner = tune.Tuner(
        trainable=trainable,
        tune_config=tune.TuneConfig(
            scheduler=replay
        ),
        run_config=tune.RunConfig(
            name=output_name,
            storage_path=os.path.join(os.getcwd(), 'results'),
            stop={cfg.pbt_args['time_attr']: cfg.epochs}
        )
    )
    result = tuner.fit()

    # Save the PBT result

    root = os.path.join('results', output_name)
    with open(os.path.join(root, 'result.pkl'), 'wb') as f:
        pickle.dump(result, f)

    # Plot histories

    trainable_names = [name for name in os.listdir(root) if 'Trainable' in name]
    for trainable_name in trainable_names:
        checkpoint_names = [name
            for name in os.listdir(os.path.join(root, trainable_name))
                if 'checkpoint' in name
        ]
        final_checkpoint_name = sorted(checkpoint_names)[-1]
        checkpoint = torch.load(os.path.join(root, trainable_name, final_checkpoint_name, 'checkpoint.pt'))
        loss_history = np.array(checkpoint['loss_history'])
        error_history = np.array(checkpoint['error_history'])
        utils.output_plot(os.path.join(root, trainable_name, final_checkpoint_name, 'checkpoint.loss'),
                          loss_history,
                          ylabel='Loss', linewidth=0.5)
        utils.output_plot(os.path.join(root, trainable_name, final_checkpoint_name, 'checkpoint.pme'),
                          error_history[:, 0],
                          ylabel='Position Median Error (m)', linewidth=0.5)
        utils.output_plot(os.path.join(root, trainable_name, final_checkpoint_name, 'checkpoint.ome'),
                          error_history[:, 1],
                          ylabel='Orientation Median Error (degree)', linewidth=0.5)

    # Plot hyperparameters

    keys = ['batch_size', 'frozen_layers', 'lr', 'weight_decay']
    names = ['Batch Size', 'Frozen Layers', 'Learning Rate', 'Weight Decay']
    with open(policy_txt, 'r') as f:
        policy = [json.loads(line) for line in f]
    # Loop through policy from end to start
    hyperparams = {key: [] for key in keys}
    x = []
    last_new_tag = None
    last_old_params = None
    for old_tag, new_tag, old_epoch, new_epoch, old_params, new_params in reversed(policy):
        if last_new_tag is None:
            for key in keys:
                hyperparams[key].append(new_params[key])
            x.append(cfg.epochs)
        elif last_new_tag is not None and old_tag != last_new_tag:
            # Tag chain ended. This means that previous changes were
            # overwritten by the last change and should be ignored.
            break
        for key in keys:
            hyperparams[key].append(new_params[key])
            hyperparams[key].append(old_params[key])
        x.append(new_epoch)
        x.append(new_epoch)
        last_new_tag = new_tag
        last_old_params = old_params
    for key in keys:
        hyperparams[key].append(last_old_params[key])
    x.append(0)
    for key, name in zip(keys, names):
        if key == 'lr':
            plt.plot(x, np.log10(hyperparams[key]), color='black')
            plt.ylabel(f'{name} (log$_{{10}}$)')
        else:
            plt.plot(x, hyperparams[key], color='black')
            plt.ylabel(name)
        if key in ('batch_size', 'frozen_layers'):
            plt.yticks(cfg.pbt_args['hyperparam_mutations'][key])
        plt.xlabel('Epoch')
        plt.savefig(os.path.join(root, f'{key}.png'))
        plt.close()

if __name__ == '__main__':
    main()
