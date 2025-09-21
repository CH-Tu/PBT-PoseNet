import argparse
import importlib
import os
import time
import datetime
import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader

from modules.criterion import PoseLoss
from modules.model import PoseNet
from modules import utils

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
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create directory

    root = os.path.join('results', output_name)
    os.makedirs(root, exist_ok=True)

    # Load training data

    print('Load training data...')
    datasets = importlib.import_module('modules.datasets')
    Dataset = getattr(datasets, cfg.dataset)
    trainset = Dataset(**cfg.train_dataset_args)
    trainloader = DataLoader(trainset, batch_size=cfg.batch_size, shuffle=True,
                             num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
                             drop_last=True)

    # Load model

    posenet = PoseNet(weights=cfg.pretrained_weights)
    posenet.freeze_weights(frozen_layers=cfg.frozen_layers)
    posenet.to(device)

    # Training settings

    criterion = PoseLoss()
    criterion.to(device)
    params = list(posenet.parameters()) + list(criterion.parameters())
    optimizer = optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    # Start training

    loss_history = []
    error_history = []
    train_start = time.time()
    print(f'Start training {output_name}...')
    for i in range(cfg.epochs):
        print(f'Epoch {i+1}/{cfg.epochs}')
        for j, data in enumerate(trainloader):
            inputs = data['image'].to(device)
            poses = data['pose'].to(device)

            # Train

            optimizer.zero_grad()
            outputs = posenet(inputs)
            loss = criterion(outputs, poses)
            if loss.isnan():
                print()
                print('Get NaN loss. Retrain.')
                return False
            loss.backward()
            optimizer.step()

            # Calculate errors

            with torch.no_grad():
                position_errors, orientation_errors = utils.cal_pose_error(outputs, poses)
                pme, ome = position_errors.median(), orientation_errors.median()

            # Record history

            loss_history.append(loss.item())
            error_history.append([pme.item(), ome.item()])
            utils.print_loss_and_error(j+1, len(trainloader), loss_history[-1], error_history[-1])
    train_end = time.time()

    # Record training time

    train_time = train_end - train_start
    with open(os.path.join(root, f'{output_name}.train_time.txt'), 'w') as f:
        f.write(str(datetime.timedelta(seconds=train_time)))

    # Save .pt file

    torch.save({
        'model': posenet.state_dict(),
        's_x': criterion.s_x.item(),
        's_q': criterion.s_q.item()
    }, os.path.join(root, f'{output_name}.pt'))

    # Output plots

    utils.output_plot(os.path.join(root, f'{output_name}.loss'), np.array(loss_history),
                      ylabel='Loss', linewidth=0.5)
    utils.output_plot(os.path.join(root, f'{output_name}.pme'), np.array(error_history)[:, 0],
                      ylabel='Position Median Error (m)', linewidth=0.5)
    utils.output_plot(os.path.join(root, f'{output_name}.ome'), np.array(error_history)[:, 1],
                      ylabel='Orientation Median Error (degree)', linewidth=0.5)

    return True

if __name__ == '__main__':
    while True:
        if main():
            break
