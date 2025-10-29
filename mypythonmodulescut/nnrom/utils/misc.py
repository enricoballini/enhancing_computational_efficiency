import os
import sys
import re
import time
import pdb
import pickle
import copy
import warnings
import fileinput

import numpy as np

from .. import minipp as pp
from . import index_utils

"""
"""

######################################################################
# data utilities:
######################################################################


def replace_pattern(file_name, search_pattern, replacement_patter):
    """
    """
    for line in fileinput.input(file_name, inplace=1):
        if search_pattern in line:
            line = line.replace(search_pattern, replacement_patter)
        sys.stdout.write(line)


def broomer(data_folder_root, training_times, dataset_ids):
    """
    """

    np.set_printoptions(precision=25)
    tol = 1e-13  

    for idx_mu in dataset_ids:
        data_folder = data_folder_root + "/" + str(idx_mu)
        simulation_times = np.loadtxt(data_folder + "/TIMES")
        pruned_simulation_times = prune_times(training_times, simulation_times)
        np.savetxt(data_folder + "/PRUNED_TRAINING_TIMES", pruned_simulation_times)

        discarded_name = "discarded"
        os.system("mkdir " + data_folder + "/" + discarded_name)

        files = os.listdir(data_folder)
        for fle in files:
            for i, letter in enumerate(fle):
                if letter == ".":

                    try:
                        time_snap = float(
                            fle[i - 1 :][:-4]
                        )  
                    except:
                        break

                    if time_snap > 1:
                        print(" ")

                    if not np.any(np.abs(time_snap - pruned_simulation_times) < tol):
                        os.rename(
                            data_folder + "/" + fle,
                            data_folder + "/" + discarded_name + "/" + fle,
                        )
                    break



def prune_times(desired_training_times, simulation_times):
    """ """
    pruned_times = np.zeros(desired_training_times.shape)
    for i, t in enumerate(desired_training_times):
        pruned_times[i] = simulation_times[np.argmin(np.abs(t - simulation_times))]

    pruned_times = np.unique(
        pruned_times
    )

    return pruned_times


def separate_words_and_numbers(string):
    """ """
    string = string.replace('_', ' ')
    words = re.findall(r'\b[A-Za-z]+\b', string)
    words = "_".join(words[:-1]) # last one is format
    numbers = re.findall(r'\b\d+\b', string)
    return words, numbers

def get_min_max(data_folder: str, var_name: str, time_file: str):
    """ """
    t_min = np.inf
    t_max = -np.inf

    snap_min_vals = None
    snap_max_vals = None

    data_folder_full_ls = os.listdir(data_folder)
    prefix = data_folder + "/"
    data_folder_dir_ls = [
        prefix + lsitem
        for lsitem in data_folder_full_ls
        if os.path.isdir(prefix + lsitem)
    ]

    for folder in data_folder_dir_ls:
        folder_full_list = os.listdir(folder)
        prefix = folder + "/"
        file_names = []
        for file_name in folder_full_list:
            words, _ = separate_words_and_numbers(file_name)
            if (os.path.isfile(prefix + file_name) and words==var_name):
                file_names.append(
                    prefix + file_name
                )

        if snap_min_vals is None:
            snap_min_vals = np.load(file_names[0])
            snap_max_vals = np.load(file_names[0])

        for file_name in file_names:
            data = np.load(file_name)
            snap_min_vals = np.minimum(snap_min_vals, data)
            snap_max_vals = np.maximum(snap_max_vals, data)

        t_min = np.minimum(
            t_min, np.loadtxt(folder + "/" + time_file)[0]
        ) 
        t_max = np.maximum(t_max, np.loadtxt(folder + "/" + time_file)[-1])

    return np.array([snap_min_vals, snap_max_vals], dtype=np.float64), np.array(
        [t_min, t_max], dtype=np.float64
    )


######################################################################
# error functions:
######################################################################


def evaluate_on_dataset_nn(
    data_folder_root, data_folder, results_folder, nn, dataset, norm_type, n_eval_pts=50
):
    """ """
    import torch

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)

    idx_cumulative = index_utils.index_cumulative(data_folder)
    idx_cumulative_hemmed = np.array([-1, *idx_cumulative])
    indeces_mu = dataset.indeces_mu

    device = "cuda"
    nn.to(device)
    nn.eval()

    idx_mu_old = -1

    with torch.no_grad():
        for idx_batch, x in enumerate(dataloader):

            idx = idx_batch + idx_cumulative_hemmed[indeces_mu[0]] + 1
            idx_mu, idx_dt = index_utils.index_map(idx, idx_cumulative)

            dofs = np.load(
                data_folder + "/" + str(idx_mu) + "/dofs_primary_vars.npy",
                allow_pickle=True,
            )
            vars_domain = np.load(
                data_folder + "/" + str(idx_mu) + "/vars_domain.npy"
            )  
            volumes_subdomains = np.load(
                data_folder + "/" + str(idx_mu) + "/volumes_subdomains.npy"
            )
            volumes_interfaces = np.load(
                data_folder + "/" + str(idx_mu) + "/volumes_interfaces.npy"
            )
            times = np.loadtxt(data_folder_root + "/TEST_TIMES")
            num_vars = dofs.shape[0]

            if idx_mu != idx_mu_old:
                err_vars_time = 999999999 * np.ones((num_vars, times.shape[0]))

            snap = copy.deepcopy(x[0]).to("cpu").detach().numpy()[0]  # ATTENTO...
            mu_t = copy.deepcopy(x[1])

            u_N_reconstructed = nn(mu_t, device).to("cpu").detach().numpy()[0]

            for idx_var in np.arange(num_vars):

                if vars_domain[idx_var] == 0:  # 0 <-> "sd"
                    vols = volumes_subdomains

                else:  # vars_domain == "intf" # 1 <-> "inf"
                    vols = volumes_interfaces

                diff = (
                    u_N_reconstructed[[*dofs[idx_var]]] - snap[[*dofs[idx_var]]]
                )  

                ref = max(np.dot(snap[[*dofs[idx_var]]] ** 2, vols), 1e-12)
                
                if norm_type == "relative":
                    err_vars_time[idx_var][idx_dt] = np.sqrt(
                        np.dot(diff**2, vols) / ref
                    )
                if norm_type == "integrated":
                    err_vars_time[idx_var][idx_dt] = np.sqrt(np.dot(diff**2, vols))

                if norm_type == "rmse":
                    err_vars_time[idx_var][idx_dt] = np.sqrt(np.sum(diff**2) / diff.shape[0]) 
                
                if norm_type == "area":
                    err_vars_time[idx_var][idx_dt] = np.sqrt(
                        np.dot(diff**2, vols) / np.sum(vols)
                    )


            np.savetxt(
                results_folder + "/" + str(idx_mu) + "/err_" + norm_type + "_vars_time",
                err_vars_time,
            )

            idx_mu_old = idx_mu

    dt_new = (
        times[-1] - times[0]
    ) / n_eval_pts  
    times_new = np.linspace(
        times[0] - dt_new, times[-1] + dt_new, n_eval_pts
    ) 

    times_new_grid = pp.TensorGrid(times_new)
    times_new_grid.compute_geometry()
    np.savetxt(data_folder + "/times_new", times_new_grid.cell_centers[0])

    err_list = 999999999 * np.ones(
        (dataset.indeces_mu.shape[0], num_vars, times_new.shape[0] - 1)
    )  

    for ii, idx_mu in enumerate(dataset.indeces_mu):
        times_old = np.loadtxt(data_folder_root + "/TEST_TIMES")
        times_old_grid = construct_time_grid(times_old)

        projection_time_ave = pp.match_grids.match_1d(
            times_new_grid, times_old_grid, tol=1e-6, scaling="averaged"
        )

        err_rel_vars_time = np.loadtxt(
            results_folder + "/" + str(idx_mu) + "/err_" + norm_type + "_vars_time"
        )

        err_list[ii, :, :] = (
            err_rel_vars_time @ projection_time_ave.T
        )  # index order: mu, num vars, time

    err_mu_ave = np.sum(err_list, axis=0) / dataset.indeces_mu.shape[0]
    np.savetxt(results_folder + "/err_" + norm_type + "_mu_ave", err_mu_ave)


def construct_time_grid(times_old):
    """ """
    nodes = (times_old[:-1] + times_old[1:]) / 2
    half_dt_init = nodes[0] - times_old[0]  
    half_dt_final = times_old[-1] - nodes[-1]
    nodes = np.array(
        [times_old[0] - half_dt_init, *nodes, times_old[-1] + half_dt_final]
    )
    times_old_grid = pp.TensorGrid(nodes)
    times_old_grid.compute_geometry()
    return times_old_grid


################################################################################
# save and load numpy
################################################################################
def save_np(data_to_save, data_folder="./data", mode="w"):
    """
    data_to_save [dict]: ex: {'data1': data1, 'data2': data2, ...}
    """
    for var in data_to_save:
        with open(data_folder + "/" + var, mode) as f:
            np.savetxt(f, data_to_save[var])


def load_np(data_to_load, data_folder):
    """
    data_to_load [list]: ex: ['data1', 'data2', ...]
    """
    out = [None] * len(data_to_load)
    for i in np.arange(len(data_to_load)):
        out[i] = np.loadtxt(data_folder + "/" + data_to_load[i])

    return out
