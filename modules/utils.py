import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import torch
from torch import linalg
from torch.utils.data import Subset
from kornia.geometry import conversions

matplotlib.use('agg')

def split_trainset(dataset, scene):
    """Split training data into trainset and validationset.

    Args:
        dataset (torch.utils.data.Dataset): Training dataset.
        scene (str): The scene in the dataset.

    Returns:
        trainset (torch.utils.data.Dataset): The trainset after spliting.
        validationset (torch.utils.data.Dataset): The validationset after spliting.
    """
    indices_val = []
    if scene == 'chess':
        indices_val = range(3100, 3500)
    elif scene == 'fire':
        indices_val = range(400, 600)
    elif scene == 'heads':
        indices_val = range(200, 300)
    elif scene == 'office':
        indices_val = range(5000, 5600)
    elif scene == 'pumpkin':
        indices_val = range(3000, 3400)
    elif scene == 'redkitchen':
        indices_val = range(6300, 7000)
    elif scene == 'stairs':
        indices_val = range(1800, 2000)
    elif scene == 'GreatCourt':
        indices_val = range(126, 276)
    elif scene == 'KingsCollege':
        indices_val = range(1099, 1219)
    elif scene == 'OldHospital':
        indices_val = range(804, 894)
    elif scene == 'ShopFacade':
        indices_val = range(210, 230)
    elif scene == 'StMarysChurch':
        indices_val = range(223, 373)
    elif scene == 'Street':
        indices_val = range(1219, 1519)
    indices_train = [i for i in range(len(dataset)) if i not in indices_val]
    trainset = Subset(dataset, indices_train)
    validationset = Subset(dataset, indices_val)
    return trainset, validationset

def quaternion_product(q, r):
    """Quaternion product (from MATLAB).

    Args:
        q, r (torch.Tensor): Input quaternions.

    Returns:
        n (torch.Tensor): Output quaternion.

    Shape:
        q: (N, 4).
        r: (N, 4).
        n: (N, 4).
    """
    n0 = r[:, 0] * q[:, 0] - r[:, 1] * q[:, 1] - r[:, 2] * q[:, 2] - r[:, 3] * q[:, 3] # (N)
    n1 = r[:, 0] * q[:, 1] + r[:, 1] * q[:, 0] - r[:, 2] * q[:, 3] + r[:, 3] * q[:, 2] # (N)
    n2 = r[:, 0] * q[:, 2] + r[:, 1] * q[:, 3] + r[:, 2] * q[:, 0] - r[:, 3] * q[:, 1] # (N)
    n3 = r[:, 0] * q[:, 3] - r[:, 1] * q[:, 2] + r[:, 2] * q[:, 1] + r[:, 3] * q[:, 0] # (N)
    n = torch.stack((n0, n1, n2, n3), dim=1) # (N, 4)
    return n

def cal_relative_pose(pose1, pose2):
    """Calculate the relative pose between two camera poses.

    Args:
        pose1, pose2 (torch.Tensor): Input camera poses.

    Returns:
        pose12 (torch.Tensor): The relative pose from camera 1 to camera 2.

    Shape:
        pose1: (N, 6).
        pose2: (N, 6).
        pose12: (N, 6).
    """
    x1, x2 = pose1[:, :3].unsqueeze(2), pose2[:, :3].unsqueeze(2) # (N, 3, 1)
    log_q1, log_q2 = pose1[:, 3:], pose2[:, 3:]                   # (N, 3)
    q1 = conversions.quaternion_log_to_exp(log_q1)                # (N, 4)
    q2 = conversions.quaternion_log_to_exp(log_q2)                # (N, 4)
    q2_inv = torch.cat((q2[:, :1], -q2[:, 1:]), dim=1)            # (N, 4)
    q12 = quaternion_product(q2_inv, q1)                          # (N, 4)
    log_q12 = conversions.quaternion_exp_to_log(q12)              # (N, 3)
    R2 = conversions.quaternion_to_rotation_matrix(q2)            # (N, 3, 3)
    x12 = R2.transpose(1, 2) @ (x1 - x2)                          # (N, 3, 1)
    x12 = x12.squeeze(2)                                          # (N, 3)
    pose12 = torch.cat((x12, log_q12), dim=1)                     # (N, 6)
    return pose12

def pose_to_matrix4x4(pose):
    """Convert the pose to 4x4 matrix in homogeneous coordinates.

    Args:
        pose (torch.Tensor): Camera poses.

    Returns:
        T (torch.Tensor): 4x4 matrices.

    Shape:
        pose: (N, 6).
        T: (N, 4, 4).
    """
    log_q = pose[:, 3:]                              # (N, 3)
    q = conversions.quaternion_log_to_exp(log_q)     # (N, 4)
    R = conversions.quaternion_to_rotation_matrix(q) # (N, 3, 3)
    t = pose[:, :3].unsqueeze(2)                     # (N, 3, 1)
    T = conversions.Rt_to_matrix4x4(R, t)            # (N, 4, 4)
    return T

def matrix4x4_to_pose(T):
    """Convert the 4x4 matrix in homogeneous coordinates to pose.

    Args:
        T (torch.Tensor): 4x4 matrices.

    Returns:
        pose (torch.Tensor): Camera poses.

    Shape:
        T: (N, 4, 4).
        pose: (N, 6).
    """
    R, t = conversions.matrix4x4_to_Rt(T)            # (N, 3, 3), (N, 3, 1)
    t = t.squeeze(2)                                 # (N, 3)
    q = conversions.rotation_matrix_to_quaternion(R) # (N, 4)
    log_q = conversions.quaternion_exp_to_log(q)     # (N, 3)
    pose = torch.hstack((t, log_q))                  # (N, 6)
    return pose

def cal_pose_error(pred, targ):
    """Calculate the camera pose errors between predicted and target poses.

    Args:
        pred (torch.Tensor): Predicted camera poses.
        targ (torch.Tensor): Target camera poses.

    Returns:
        position_errors (torch.Tensor): Position errors in meters.
        orientation_errors (torch.Tensor): Orientation errors in degrees.

    Shape:
        pred: (N, 6).
        targ: (N, 6).
        position_errors: (N).
        orientation_errors: (N).
    """
    rel_pose = cal_relative_pose(pred, targ)                        # (N, 6)
    x = rel_pose[:, :3]                                             # (N, 3)
    log_q = rel_pose[:, 3:]                                         # (N, 3)
    q = conversions.quaternion_log_to_exp(log_q)                    # (N, 4)
    position_errors = linalg.norm(x, dim=1)                         # (N)
    orientation_errors = conversions.rad2deg(2*torch.acos(q[:, 0])) # (N)
    return position_errors, orientation_errors

def print_loss_and_error(iteration, total_iterations, loss, errors):
    """Clean the line and print the loss and error.

    Args:
        iteration (int): This iteration.
        total_iterations (int): Total iterations.
        loss (float): Loss value.
        errors (list): [position error, orientation error].
    """
    string = (f'{iteration}/{total_iterations} - loss: {loss:.3f}' +
              f' - error: {errors[0]:.3f} m, {errors[1]:.3f} degree')
    space = '                                                            '
    print(f'\r{space}', end='\r')
    if iteration != total_iterations:
        print(string, end='', flush=True)
    else:
        print(string)

def output_plot(output_name, history, xlabel='Iteration', ylabel='', ylim=None, linewidth=1.5):
    """Output plot and values of the history.

    Args:
        output_name (str): Output name.
        history (numpy.ndarray): History.
        xlabel (str): X-label of the plot.
        ylabel (str): Y-label of the plot.
        ylim (tuple): Y-limit of the plot. (bottom, top).
        linewidth (float): Line width.
    """
    np.savetxt(f'{output_name}.txt', history)
    plt.plot(history, linewidth=linewidth)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if ylim is None:
        y_min = history.min()
        y_max = np.percentile(history, 99)
        y_range = y_max - y_min
        bottom = y_min - y_range * 0.05
        top = y_max + y_range * 0.05
        plt.ylim((bottom, top))
    else:
        plt.ylim(ylim)
    plt.savefig(f'{output_name}.png')
    plt.close()

def output_plot_2(output_name, train_history, val_iter_history, val_history,
                  xlabel='Iteration', ylabel='', ylim=None, train_linewidth=0.5, val_linewidth=1.5):
    """Output plot and values of the history.
 
    Args:
        output_name (str): Output name.
        train_history (numpy.ndarray): Training history.
        val_iter_history (list): The iteration history of validation.
        val_history (numpy.ndarray): Validation history.
        xlabel (str): X-label of the plot.
        ylabel (str): Y-label of the plot.
        ylim (tuple): Y-limit of the plot. (bottom, top).
    """
    np.savetxt(f'{output_name}.train.txt', train_history)
    np.savetxt(f'{output_name}.val.txt', val_history)
    plt.plot(train_history, linewidth=train_linewidth)
    plt.plot(val_iter_history, val_history, linewidth=val_linewidth)
    plt.legend(['Training', 'Validation'])
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if ylim is None:
        y_min = min(train_history.min(), val_history.min())
        y_max = max(np.percentile(train_history, 99).max(), val_history.max())
        y_range = y_max - y_min
        bottom = y_min - y_range * 0.05
        top = y_max + y_range * 0.05
        plt.ylim((bottom, top))
    else:
        plt.ylim(ylim)
    plt.savefig(f'{output_name}.png')
    plt.close()
