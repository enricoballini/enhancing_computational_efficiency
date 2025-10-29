import os
import pdb

import numpy as np


"""

"""


def index_map(idx, idx_cumulative):
    """ """
    idx_cumulative_hemmed = np.array([-1, *idx_cumulative])

    idx_mu = np.where(idx_cumulative_hemmed < idx)[0][-1]
    idx_dt = int(idx - idx_cumulative_hemmed[idx_mu]) - 1
    return idx_mu, idx_dt


def index_cumulative(data_folder):
    """"""
    subfolders = np.sort(np.array(next(os.walk(data_folder))[1]).astype(np.int32))
    idx_vect = np.zeros(len(subfolders))

    for i, subfolder in enumerate(subfolders):
        idx_vect[i] = np.loadtxt(
            data_folder + "/" + str(subfolder) + "/PRUNED_TRAINING_TIMES"
        ).shape[0]

    idx_cumulative = np.cumsum(idx_vect) - 1 
    return idx_cumulative.astype(int)


def get_time_from_indeces_slow(data_folder, idx_mu, idx_dt):
    """
    """

    subfolders = sorted(next(os.walk(data_folder))[1])
    subfolder = subfolders[idx_mu]  
    times = np.loadtxt(data_folder + "/" + subfolder + "/PRUNED_TRAINING_TIMES")

    return times[idx_dt]


def get_time_from_indeces(data_folder, idx_mu, idx_dt):
    """ """
    times = np.loadtxt(data_folder + "/" + str(idx_mu) + "/PRUNED_TRAINING_TIMES")

    return np.array([times[idx_dt]])
