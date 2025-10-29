import pdb
import os
import sys

import numpy as np

import time
from datetime import date

from . import viz
from . import misc

os.system("clear")


##########################################################################################
# utilities
#########################################################################################


def _cronometer(function):
    """
    """

    def inner(*args, **kwargs):  #
        if kwargs["clock"]:

            cronometer_folder = kwargs[
                "cronometer_folder"
            ]  

            del kwargs["cronometer_folder"]

            t0 = time.time()
            value = function(*args, **kwargs)
            t1 = time.time() - t0

            
            save_np(
                {str(function.__name__): np.array([t1])},
                data_folder=cronometer_folder,
                mode="a",
            )

        else:
            value = function(*args, **kwargs)
        return value

    return inner


##########################################################################################
# utilities
#########################################################################################


def prepare_model_pod_for_timing(test_id, data_folder, do_monolithic, settings):
    """ """

    if test_id == 1:
        off = OfflineCase1(data_folder)
        on = OnlinePodCase1()

    if test_id == 2:
        off = OfflineCase2(data_folder)
        on = OnlinePodCase2()

    if test_id == 3:
        off = OfflineCase3(data_folder)
        on = OnlinePodCase3()

    off.generate_original_grid()
    on.generate_original_grid()

    n_snap_phi = settings["n_snap_phi"]

    if do_monolithic:
        n_modes_to_use = {"all": settings["n_modes_to_use"]}
    else:
        n_modes_to_use = {
            "ph": settings["n_modes_to_use"],
            "pl": settings["n_modes_to_use"],
            "lmbda": settings["n_modes_to_use"],
        }

    off.load_snapshots(n_snap_phi, shuffle=False)
    off.compute_svd(do_monolithic=do_monolithic, save=False, clock=False)
    off.truncate_U(n_modes_to_use, clock=False)
    Phi = off.assemble_phi()

    return on, Phi


def prepare_model_nn_for_timing(results_folder):
    """ """
    nn = torch.load(results_folder + "/model_trained.pth")
    nn.forward = online_nn.forward.__get__(nn, Dlrom)
    nn.to(device="cuda")
    nn.eval()

    return nn


@_cronometer
def run_model_fom(
    online_class,
    params,
    clock=True,
):
    """
    """
    A, b, _ = online_class.assemble_full_order_A_rhs(params, clock=False)
    solution_fom = np.linalg.solve(A.todense(), b)


@_cronometer
def run_model_pod(
    online_class,
    params,
    Phi,
    clock=True,
):
    """ """
    A, b, _ = online_class.assemble_full_order_A_rhs(params, clock=False)
    solution_reduced = np.linalg.solve(Phi.T @ A @ Phi, Phi.T @ b)
    sol_reconstructed = Phi @ solution_reduced


@_cronometer
def run_model_nn(
    neural_network,
    params,
    clock=True,
):
    """ """
    sol_reconstructed = neural_network(params, device="cuda")


def time_model_fom(online_class, data_folder):
    """ """

    cronometer_folder = data_folder + "/timing"
    os.system(
        "rm -r " + cronometer_folder
    )  
    os.system("mkdir -p " + cronometer_folder)

    for i in np.arange(
        900, 930, 1
    ):  
        print(i)
        param_tmp = np.loadtxt(
            data_folder + "/mu_param_" + str(i)
        )  

        run_model_fom(
            online_class, param_tmp, clock=True, cronometer_folder=cronometer_folder
        )


def time_model_pod(online_class, Phi, data_folder):
    """ """

    cronometer_folder = data_folder + "/timing"

    for i in np.arange(900, 930, 1):
        print(i)
        param_tmp = np.loadtxt(data_folder + "/mu_param_" + str(i))

        run_model_pod(
            online_class,
            param_tmp,
            Phi,
            clock=True,
            cronometer_folder=cronometer_folder,
        )


def time_model_nn(neural_network, data_folder):
    """ """

    cronometer_folder = data_folder + "/timing"

    for i in np.arange(900, 930, 1):
        print(i)
        param_tmp = np.loadtxt(data_folder + "/mu_param_" + str(i))

        param_tmp = torch.tensor(param_tmp, dtype=torch.float32)
        run_model_nn(
            neural_network, param_tmp, clock=True, cronometer_folder=cronometer_folder
        )


def unique_box_plot(test_id, data_folder, save_folder):
    """ """
    fom = np.loadtxt(data_folder + "/timing/run_model_fom")
    pod = np.loadtxt(data_folder + "/timing/run_model_pod")
    nn = np.loadtxt(data_folder + "/timing/run_model_nn")

    data = {"FOM": fom, "POD": pod, "DL-ROM": nn}

    if test_id == 1:
        viz.plt_boxplot_dict(
            data, save_folder, y_lim_1=[0.56, 0.61], y_lim_2=[0.0, 0.002], fontsize=16
        )
    if test_id == 2:
        viz.plt_boxplot_dict(
            data, save_folder, y_lim_1=[13, 24], y_lim_2=[0.0, 0.003], fontsize=16
        )
    if test_id == 3:
        viz.plt_boxplot_dict(
            data, save_folder, y_lim_1=[2.8, 3.6], y_lim_2=[0.0, 0.002], fontsize=16
        )


def time_averaged(data_folder, save_folder, method):
    """ """

    time_list = np.loadtxt(data_folder + "/run_model_" + method)
    time_ave = np.array([np.sum(time_list) / time_list.shape[0]])
    print("\ntime_ave = ", time_ave)
    print("\n")

    np.savetxt(save_folder + "/time_ave_" + method, time_ave)


def time_saving(data_folder_fom, data_folder_rom, save_folder, rom_method):
    """
    """

    t_fom = np.loadtxt(data_folder_fom + "/time_ave_fom")
    t_rom = np.loadtxt(data_folder_rom + "/time_ave_" + rom_method)

    saving = np.array([(t_fom - t_rom) / t_fom * 100])

    print("saving = ", saving)
    np.savetxt(save_folder + "/time_saving_" + rom_method, saving)

