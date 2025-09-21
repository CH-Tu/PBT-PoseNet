import argparse
import importlib
import os
import numpy as np
import torch
from torch.utils.data import DataLoader

from modules.model import PoseNet
from modules import utils

def main():
    """
    Args:
        config (str): The configuration name in config.py.
        pt (str): Model .pt file.
    """

    # Import configuration

    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', help='the configuration name in config.py',
                        metavar='str', required=True)
    parser.add_argument('-p', '--pt', help='model .pt file',
                        metavar='str', required=True)
    args = parser.parse_args()
    configs = importlib.import_module('modules.configs')
    cfg = getattr(configs, args.config)
    root = os.path.dirname(args.pt)
    output_name = os.path.splitext(os.path.basename(args.pt))[0]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load testing data

    print('Load testing data...')
    datasets = importlib.import_module('modules.datasets')
    Dataset = getattr(datasets, cfg.dataset)
    testset = Dataset(**cfg.test_dataset_args)
    testloader = DataLoader(testset, batch_size=1, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)

    # Load model

    posenet_state_dict = torch.load(args.pt, map_location=device)
    posenet = PoseNet()
    posenet.to(device)
    posenet.load_state_dict(posenet_state_dict['model'])
    posenet.eval()

    # Start testing

    errors = []
    preds = []
    total_inference_time = 0
    print(f'Start testing {output_name}...')
    with torch.no_grad():
        for data in testloader:
            image_name = data['image_name'][0]
            input = data['image'].to(device)
            pose = data['pose'].to(device)

            # Test

            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            output = posenet(input)
            end_event.record()
            torch.cuda.synchronize()
            inference_time = start_event.elapsed_time(end_event)
            total_inference_time += inference_time

            # Calculate error

            position_error, orientation_error = utils.cal_pose_error(output, pose)
            errors.append([image_name, position_error.item(), orientation_error.item()])

            # Record prediction

            pred = output.squeeze().cpu().tolist()
            preds.append([image_name, *pred])

    # Output testing results

    np.savetxt(os.path.join(root, f'{output_name}.errors.txt'), np.array(errors), fmt='%s', delimiter=' ')
    np.savetxt(os.path.join(root, f'{output_name}.preds.txt'), np.array(preds), fmt='%s', delimiter=' ')
    errors = np.array([error[1:] for error in errors])
    median_error = np.median(errors, axis=0)
    np.savetxt(os.path.join(root, f'{output_name}.pme.test.txt'), median_error[:1])
    np.savetxt(os.path.join(root, f'{output_name}.ome.test.txt'), median_error[1:])
    inference_time = total_inference_time / len(testloader)
    with open(os.path.join(root, f'{output_name}.infer_time.txt'), 'w') as f:
        f.write(f'{inference_time:.3f} ms')

    print(f'Testing median error: {median_error[0]:.3f} m, {median_error[1]:.3f} degree')
    print(f'Inference time: {inference_time:.3f} ms')

if __name__ == '__main__':
    main()
