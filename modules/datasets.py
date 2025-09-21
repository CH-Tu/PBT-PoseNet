import os
from zipfile import ZipFile
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.io import read_image
from torchvision.transforms import v2
from kornia.geometry import conversions

class SevenScenes(Dataset):
    """7-Scenes Dataset.

    Attributes:
        image_names (list): Image names.
        images (torch.Tensor): Images.
        poses (torch.Tensor): Camera poses.
    """

    def __init__(self, root, scene, train=True, transform=v2.ToDtype(torch.float32, scale=True)):
        """
        Args:
            root (str): The root directory of 7-Scenes dataset.
            scene (str): The scene in 7-Scenes dataset.
            train (bool): If True, return training data; else, return testing data.
            transform (torchvision.transforms.v2): Image transformation.
        """
        root = os.path.join(root, scene)
        zip_paths = [os.path.join(root, file)
            for file in os.listdir(root)
                if os.path.splitext(file)[1] == '.zip'
        ]
        for zip_path in zip_paths:
            with ZipFile(zip_path, 'r') as zf:
                unzipped = True
                files = zf.namelist()
                for file in files:
                    if os.path.basename(file) == 'Thumbs.db':
                        files.remove(file)
                    elif os.path.basename(file) == '':
                        if not os.path.isdir(os.path.join(root, file)):
                            unzipped = False
                    else:
                        if not os.path.isfile(os.path.join(root, file)):
                            unzipped = False
                if not unzipped:
                    zf.extractall(path=root, members=files)

        seq_dir_names = []
        seq_frames = []
        if train:
            split_txt_path = os.path.join(root, 'TrainSplit.txt')
        else:
            split_txt_path = os.path.join(root, 'TestSplit.txt')
        with open(split_txt_path, 'r') as f:
            for line in f:
                seq_dir_names.append(f'seq-{int(line.split("sequence")[-1]):02d}')
                seq_frames.append(int(len(os.listdir(os.path.join(root, seq_dir_names[-1])))/3))

        total_frames = sum(seq_frames)
        image_temp = read_image(os.path.join(root, seq_dir_names[0], 'frame-000000.color.png'))
        image_temp = transform(image_temp)
        height, width = image_temp.shape[-2:]
        image_names = [None] * total_frames
        images = torch.empty(total_frames, 3, height, width)
        poses = torch.empty(total_frames, 6)

        index = 0
        for i, seq_dir_name in enumerate(seq_dir_names):
            for frame in range(seq_frames[i]):
                frame_name = f'frame-{frame:06d}'
                image_name = os.path.join(seq_dir_name, f'{frame_name}.color.png')
                image_names[index] = image_name
                image_path = os.path.join(root, image_name)
                image = read_image(image_path)
                image = transform(image)
                images[index] = image
                pose_txt_path = os.path.join(root, seq_dir_name, f'{frame_name}.pose.txt')
                T = np.loadtxt(pose_txt_path, dtype='float32') # homogeneous transformation matrix (camera to world)
                R = torch.tensor(T[:3, :3])
                t = torch.tensor(T[:3, 3])
                q = conversions.rotation_matrix_to_quaternion(R)
                log_q = conversions.quaternion_exp_to_log(q)
                pose = torch.cat((t, log_q))
                poses[index] = pose
                index += 1

        self.image_names = image_names
        self.images = images
        self.poses = poses

    def __len__(self):
        return self.images.shape[0]

    def __getitem__(self, idx):
        """
        Args:
            idx (int): Input index.

        Returns:
            {'image_name' (str): Image name,
             'image' (torch.Tensor): Image,
             'pose' (torch.Tensor): The camera pose of the image.}

        Shape:
            {'image_name': None,
             'image': (3, height, width),
             'pose': (6).}
        """
        return {
            'image_name': self.image_names[idx],
            'image': self.images[idx],
            'pose': self.poses[idx]
        }

class CambridgeLandmarks(Dataset):
    """Cambridge Landmarks Dataset.

    Attributes:
        image_names (list): Image names.
        images (list): Images.
        poses (list): Camera poses.
    """

    def __init__(self, root, scene, train=True, transform=v2.ToDtype(torch.float32, scale=True)):
        """
        Args:
            root (str): The root directory of Cambridge Landmarks dataset.
            scene (str): The scene in Cambridge Landmarks dataset.
            train (bool): If True, return training data; else, return testing data.
            transform (torchvision.transforms.v2): Image transformation.
        """
        root = os.path.join(root, scene)
        if train:
            txt_path = os.path.join(root, 'dataset_train.txt')
        else:
            txt_path = os.path.join(root, 'dataset_test.txt')

        lines = []
        with open(txt_path, 'r') as f:
            for line in f:
                strings = line.split()
                if len(strings) == 8:
                    lines.append(strings)
        lines = sorted(lines, key=lambda x: x[0])

        image_names = []
        images = []
        poses = []
        for line in lines:
            image_names.append(line[0])
            image = read_image(os.path.join(root, line[0]))
            image = transform(image)
            images.append(image)
            x = torch.tensor([float(string) for string in line[1:4]])
            q = torch.tensor([float(string) for string in line[4:]])
            log_q = conversions.quaternion_exp_to_log(q)
            poses.append(torch.cat((x, log_q)))

        self.image_names = image_names
        self.images = images
        self.poses = poses

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        """
        Args:
            idx (int): Input index.

        Returns:
            {'image_name' (str): Image name,
             'image' (torch.Tensor): Image,
             'pose' (torch.Tensor): The camera pose of the image.}

        Shape:
            {'image_name': None,
             'image': (3, height, width),
             'pose': (6).}
        """
        return {
            'image_name': self.image_names[idx],
            'image': self.images[idx],
            'pose': self.poses[idx]
        }
