import sys
import os
import pdb
import pickle

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import torch


sys.path.append("/home/inspiron/Desktop/PhD/datapaper4-eni/mypythonmodules")
sys.path.append("/home/inspiron/Desktop/PhD/datapaper4-eni/eni_venv/porepy/src")

sys.path.append("/home/loq/Desktop/PhD/datapaper4-eni/mypythonmodules")
sys.path.append("/home/loq/Desktop/PhD/datapaper4-eni/eni_venv/porepy/src")

import porepy as pp
from model_fom_case_eni import ModelCaseEni
from sub_model_fom_case_eni import SubModelCaseEni

os.system("clear")

def array_to_scientific_latex(arr):
    latex_list = []
    for num in arr:
        exponent = int(np.floor(np.log10(np.abs(num)))) if num != 0 else 0
        mantissa = num / (10**exponent)
        latex_str = f"${mantissa:.2f}\\times 10^{{{exponent}}}$"
        latex_list.append(latex_str)
    return latex_list

def compute_cff(tractions):
    """ """
    friction_coeff = 0.45
    dim = 3
    normal_area = np.load("/mnt/usb/here/data/mech/0/normal_area.npy")
    normal = normal_area / np.linalg.norm(normal_area, ord=2)

    normal_projection = pp.map_geometry.normal_matrix(normal=normal)
    tangential_projetion = pp.map_geometry.tangent_matrix(normal=normal)
    T_vect_frac = np.reshape(tractions, (dim, -1), order="F")

    T_normal = normal_projection @ T_vect_frac
    T_normal_normal = np.dot(normal, T_normal)
    T_tangential = tangential_projetion @ T_vect_frac
    T_tangential_norm = np.linalg.norm(T_tangential.T, ord=2, axis=1)

    cff = T_tangential_norm - friction_coeff * T_normal_normal
    return cff


if __name__ == "__main__":


    data_folder_root = "/mnt/usb/here/data"
    data_folder_mech = "/mnt/usb/here/data/mech"

    results_folder_root = "./results"
    results_folder_nn = "./results/nn"


    training_dataset_id = np.loadtxt(
        data_folder_root + "/training_dataset_id", dtype=np.int32
    )
    validation_dataset_id = np.loadtxt(
        data_folder_root + "/validation_dataset_id", dtype=np.int32
    )
    test_dataset_id = np.loadtxt(data_folder_root + "/test_dataset_id", dtype=np.int32)


    times = np.array([7305, 14610])

    nn = torch.load("./results/nn/model_trained.pth")
    nn.set_forward_mode("online")
    nn.to("cuda")
    nn.eval()


    snap_template = np.load(
                data_folder_mech
                + "/0/traction_fracture_vector_0.0.npy")
    snap_shape = snap_template.shape[0]
    snap_shape = 980

    with open(data_folder_mech +"/0/sd_fract.pkl", "rb") as fle:
        sd_fract = pickle.load(fle)

    for time in times:

        cff_matrix_fom = np.zeros((test_dataset_id.shape[0], snap_shape))
        cff_matrix_rom = np.zeros((test_dataset_id.shape[0], snap_shape))
        mu_params_matrix = np.zeros((test_dataset_id.shape[0], 5))

        # load data: ------------------------
        for ii, idx_mu in enumerate(test_dataset_id):
            print(idx_mu)

            tractions_fom = np.load(
                data_folder_mech
                + "/"
                + str(idx_mu)
                + "/traction_fracture_vector_"
                + str(time)
                + ".0.npy")
            
            cff_matrix_fom[ii] = compute_cff(tractions_fom)
            
            param = np.load(data_folder_root + "/mu_param_" + str(idx_mu) + ".npy")[
                    [0, 1, 2, 3, 5]
                    ]  # TODO: i manually remove some fixed params
            mu_params_matrix[ii] = param

            param_torch = torch.tensor(param, dtype=torch.float32)
            time_torch = torch.atleast_1d(torch.tensor(time, dtype=torch.float32))

            tractions_rom = nn(torch.cat((param_torch, time_torch)), "cuda").detach().cpu().numpy()
            cff_matrix_rom[ii] =  compute_cff(tractions_rom)


        # compute mean, variance, error: -------------------------
        cff_mean_fom = np.mean(cff_matrix_fom, axis=0) 
        cff_std = np.sqrt(np.var(cff_matrix_fom - cff_mean_fom, axis=0))
        
        assert np.all(np.isclose(cff_std, np.std(cff_matrix_fom, axis=0))) 
        
        cff_err_squared = 1/test_dataset_id.shape[0] * np.sqrt(np.sum((cff_matrix_rom-cff_matrix_fom)**2, axis=0))
        cff_err_std = np.std(cff_matrix_rom-cff_matrix_fom, axis=0)

        # make vtu:---------------
        exporter = pp.Exporter(
            sd_fract,
            file_name="cff_var_err",
            folder_name="./results",
        )
        exporter.write_vtu(
                [("cff_mean_fom", cff_mean_fom/1e5), ("cff_std", cff_std/1e5), ("cff_err", cff_err_squared/1e5), ("cff_err_std", cff_err_std/1e5)], time_step=time
            )
        exporter.write_pvd()
