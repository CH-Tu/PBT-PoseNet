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
from ray.tune.schedulers import PopulationBasedTraining

from modules.criterion import PoseLoss
from modules.model import PoseNet
from modules import utils

matplotlib.use('agg')

class Trainable(tune.Trainable):
    """Ray Tune Class API.

    Attributes:
        trainset (torch.utils.data.Dataset): Training dataset.
        trainloader (torch.utils.data.DataLoader): Training dataLoader.
        validationset (torch.utils.data.Dataset): Validation dataset.
        validationloader (torch.utils.data.DataLoader): Validation dataLoader.
        posenet (torch.nn.Module): PoseNet.
        criterion (torch.nn.Module): Loss function.
        optimizer (torch.optim.Optimizer): Optimizer.
        train_loss_history (list): Training loss history.
        train_error_history (list): Training error history.
        val_iter_history (list): The iteration history of validation.
        val_loss_history (list): Validation loss history.
        val_error_history (list): Validation error history.
        _cfg (easydict.EasyDict): Tuning configuration.
        _device (torch.device): The device on which tensor will be allocated.
    """

    def setup(self, hyperparams, cfg):
        """Tuning initialization.

        Args:
            hyperparams (dict): Hyperparameters.
            cfg (easydict.EasyDict): Tuning configuration.
        """
        self._cfg = cfg
        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        datasets = importlib.import_module('modules.datasets')
        Dataset = getattr(datasets, cfg.dataset)
        dataset = Dataset(**cfg.train_dataset_args)
        trainset, validationset = utils.split_trainset(dataset, cfg.scene)
        self.trainset = trainset
        self.validationset = validationset
        self.initialize(hyperparams, trainset, validationset, cfg)

    def initialize(self, hyperparams, trainset, validationset, cfg):
        """Training initialization.

        Args:
            hyperparams (dict): Hyperparameters.
            trainset (torch.utils.data.Dataset): Training dataset.
            validationset (torch.utils.data.Dataset): Validation dataset.
            cfg (easydict.EasyDict): Tuning configuration.
        """

        # Load data

        trainloader = DataLoader(trainset, batch_size=hyperparams['batch_size'], shuffle=True,
                                 num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
                                 drop_last=True)
        validationloader = DataLoader(validationset, batch_size=cfg.val_batch_size, shuffle=False,
                                      num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)
        self.trainloader = trainloader
        self.validationloader = validationloader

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
        self.train_loss_history = []
        self.train_error_history = []
        self.val_iter_history = []
        self.val_loss_history = []
        self.val_error_history = []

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
        self.train_loss_history = checkpoint['train_loss_history']
        self.train_error_history = checkpoint['train_error_history']
        self.val_iter_history = checkpoint['val_iter_history']
        self.val_loss_history = checkpoint['val_loss_history']
        self.val_error_history = checkpoint['val_error_history']

    def step(self):
        """Training.

        Returns:
            {'loss' (float): The mean loss of validation.,
             'position_error' (float): The position median error of validation.}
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

            self.train_loss_history.append(loss.item())
            self.train_error_history.append([pme.item(), ome.item()])

        # Start validation

        losses = torch.tensor([], device=self._device)
        errors = torch.tensor([], device=self._device)
        self.posenet.eval()
        with torch.no_grad():
            for data in self.validationloader:
                inputs = data['image'].to(self._device)
                poses = data['pose'].to(self._device)

                # Validate

                outputs = self.posenet(inputs)

                # Calculate validation loss and errors

                loss = self.criterion(outputs, poses)
                losses = torch.cat((losses, loss.unsqueeze(0)))
                position_errors, orientation_errors = utils.cal_pose_error(outputs, poses)
                errors = torch.cat((
                    errors,
                    torch.stack((position_errors, orientation_errors), dim=1)
                ))

            # Record history

            loss = losses.mean()
            pme = errors[:, 0].median()
            ome = errors[:, 1].median()
            self.val_iter_history.append(len(self.train_loss_history))
            self.val_loss_history.append(loss.item())
            self.val_error_history.append([pme.item(), ome.item()])
        self.posenet.train()

        # Return metrics

        metrics = {'loss': loss.item(), 'position_error': pme.item()}
        if loss.isnan():
            metrics['loss'] = 1e8
        if pme.isnan():
            metrics['position_error'] = 1e8
        return metrics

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
            'train_loss_history': self.train_loss_history,
            'train_error_history': self.train_error_history,
            'val_iter_history': self.val_iter_history,
            'val_loss_history': self.val_loss_history,
            'val_error_history': self.val_error_history
        }, os.path.join(checkpoint_dir, 'checkpoint.pt'))
        return checkpoint_dir

    def reset_config(self, new_hyperparams):
        """Reset hyperparams.
        
        Args:
            new_hyperparams (dict): New hyperparameters.
        """
        self.initialize(new_hyperparams, self.trainset, self.validationset, self._cfg)
        return True

def main():
    """
    Args:
        config (str): The configuration name in config.py.
        output_name (str): The name for output files.
    """

    # Import configuration

    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', help='the configuration name in config.py',
                        metavar='str', required=True)
    parser.add_argument('-o', '--output_name', help='the name for output files',
                        metavar='str', required=True)
    args = parser.parse_args()
    configs = importlib.import_module('modules.configs')
    cfg = getattr(configs, args.config)
    output_name = args.output_name

    # Tuning

    trainable = tune.with_parameters(Trainable, cfg=cfg)
    trainable = tune.with_resources(trainable, cfg.resources)
    scheduler = PopulationBasedTraining(**cfg.pbt_args)
    tuner = tune.Tuner(
        trainable=trainable,
        tune_config=tune.TuneConfig(
            scheduler=scheduler,
            num_samples=cfg.num_samples,
            reuse_actors=True
        ),
        run_config=tune.RunConfig(
            name=output_name,
            storage_path=os.path.join(os.getcwd(), 'ray_results'),
            checkpoint_config=tune.CheckpointConfig(
                num_to_keep=cfg.checkpoint_num_to_keep,
                checkpoint_frequency=cfg.checkpoint_interval
            ),
            stop={cfg.pbt_args['time_attr']: cfg.epochs}
        )
    )
    results = tuner.fit()

    # Save tuning results

    root = os.path.join('ray_results', output_name)
    with open(os.path.join(root, 'results.pkl'), 'wb') as f:
        pickle.dump(results, f)
    df = results.get_dataframe().sort_values(by=cfg.pbt_args['metric'])
    df.to_json(os.path.join(root, 'results.json'), orient='records', lines=True)

    # Plot histories

    trainable_names = [name for name in os.listdir(root) if 'Trainable' in name]
    for trainable_name in trainable_names:
        checkpoint_names = [name
            for name in os.listdir(os.path.join(root, trainable_name))
                if 'checkpoint' in name
        ]
        final_checkpoint_name = sorted(checkpoint_names)[-1]
        checkpoint = torch.load(os.path.join(root, trainable_name, final_checkpoint_name, 'checkpoint.pt'))
        train_loss_history = np.array(checkpoint['train_loss_history'])
        train_error_history = np.array(checkpoint['train_error_history'])
        val_iter_history = np.array(checkpoint['val_iter_history'])
        val_loss_history = np.array(checkpoint['val_loss_history'])
        val_error_history = np.array(checkpoint['val_error_history'])
        utils.output_plot_2(os.path.join(root, trainable_name, final_checkpoint_name, 'checkpoint.loss'),
                            train_loss_history,
                            val_iter_history, val_loss_history,
                            ylabel='Loss')
        utils.output_plot_2(os.path.join(root, trainable_name, final_checkpoint_name, 'checkpoint.pme'),
                            train_error_history[:, 0],
                            val_iter_history, val_error_history[:, 0],
                            ylabel='Position Median Error (m)')
        utils.output_plot_2(os.path.join(root, trainable_name, final_checkpoint_name, 'checkpoint.ome'),
                            train_error_history[:, 1],
                            val_iter_history, val_error_history[:, 1],
                            ylabel='Orientation Median Error (degree)')

    # Plot hyperparameters

    hyperparams = []
    x = []
    keys = ['batch_size', 'frozen_layers', 'lr', 'weight_decay']
    names = ['Batch Size', 'Frozen Layers', 'Learning Rate', 'Weight Decay']
    for name in os.listdir(root):
        if 'pbt_policy' in name:
            with open(os.path.join(root, name), 'r') as f:
                policy = [json.loads(line) for line in f]
            # Loop through policy from end to start
            hyperparams.append({key: [] for key in keys})
            x.append([])
            last_new_tag = None
            last_old_params = None
            for old_tag, new_tag, old_epoch, new_epoch, old_params, new_params in reversed(policy):
                if last_new_tag is None:
                    for key in keys:
                        hyperparams[-1][key].append(new_params[key])
                    x[-1].append(cfg.epochs)
                elif last_new_tag is not None and old_tag != last_new_tag:
                    # Tag chain ended. This means that previous changes were
                    # overwritten by the last change and should be ignored.
                    break
                for key in keys:
                    hyperparams[-1][key].append(new_params[key])
                    hyperparams[-1][key].append(old_params[key])
                x[-1].append(new_epoch)
                x[-1].append(new_epoch)
                last_new_tag = new_tag
                last_old_params = old_params
            for key in keys:
                hyperparams[-1][key].append(last_old_params[key])
            x[-1].append(0)
    for key, name in zip(keys, names):
        if key == 'lr':
            for i in range(len(hyperparams)):
                plt.plot(x[i], np.log10(hyperparams[i][key]), color='black', alpha=1/len(hyperparams))
            plt.ylabel(f'{name} (log$_{{10}}$)')
        else:
            for i in range(len(hyperparams)):
                plt.plot(x[i], hyperparams[i][key], color='black', alpha=1/len(hyperparams))
            plt.ylabel(name)
        if key in ('batch_size', 'frozen_layers'):
            plt.yticks(cfg.pbt_args['hyperparam_mutations'][key])
        plt.xlabel('Epoch')
        plt.savefig(os.path.join(root, f'{key}.png'))
        plt.close()

if __name__ == '__main__':
    main()
