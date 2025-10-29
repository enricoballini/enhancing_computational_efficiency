import os
import sys
import inspect
import pdb
import time as time_package
import warnings
import pickle
import copy
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import scipy as sp
import numpy as np
import torch
from torch import nn
import torchsummary
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from ..utils import misc
from ..utils import index_utils

pp_path = "../porepy/src"
if pp_path not in sys.path:
    sys.path.append(pp_path)

import porepy as pp


def myprint(var):
    print("\n" + var + " = ", eval(var))





default_encoder = None
default_decoder = None
default_blu = None


def load_data(args):
    """
    - load takes most of the time, no idea how to improve it
    """
    i = args[0]
    idx_mu = args[1]
    u_N_blu = args[2]
    time = args[3]

    u_ref = np.load("./data/mech/" + str(idx_mu) + "/displacement_" + str(0.0) + ".npy")
    
    stress_tensor_grad = sp.sparse.load_npz(
        "./data/mech/" + str(idx_mu) + "/stress_tensor_grad_" + str(time) + ".npz"
    )

    u = np.load("./data/mech/" + str(idx_mu) + "/displacement_" + str(time) + ".npy")

    face_area = np.repeat(np.load("./data/mech/" + str(idx_mu) + "/face_area.npy"), 3)

    delta_u = u - u_ref

    delta_u_nn = u_N_blu - torch.tensor(u_ref, dtype=torch.float32)

    stress_tensor_grad_coo = stress_tensor_grad.tocoo()
    stress_tensor_grad_tensor = torch.sparse.FloatTensor(
        torch.tensor(
            np.array([stress_tensor_grad_coo.row, stress_tensor_grad_coo.col]),
            dtype=torch.int64,
        ),
        torch.tensor(stress_tensor_grad_coo.data, dtype=torch.float32),
        torch.Size(stress_tensor_grad_coo.shape),
    )
    return (
        torch.tensor((stress_tensor_grad * delta_u) / face_area, dtype=torch.float32),
        torch.matmul(stress_tensor_grad_tensor, delta_u_nn)
        / torch.tensor(face_area, dtype=torch.float32),
    )


def compute_scaling_matrices(snap_range, mu_range, time_range, scaling_mu_range="01"):
    """

    """
    epsilon = (
        1e-12  # some cells may see saturation=0 for the entire simulation, so min=max=0
    )

    values = 1 / (np.maximum(snap_range[1] - snap_range[0], epsilon))
    A_snap = torch.tensor(
        values, requires_grad=False, dtype=torch.float32
    )  
    b_snap = -torch.tensor(
        snap_range[0] / (np.maximum(snap_range[1] - snap_range[0], epsilon)),
        requires_grad=False,
        dtype=torch.float32,
    )

    if scaling_mu_range == "01":
        A_mu = 1 / np.maximum(mu_range[1] - mu_range[0], epsilon)
        b_mu = -(mu_range[0] / np.maximum(mu_range[1] - mu_range[0], epsilon))

    if scaling_mu_range == "-11":
        A_mu = 2 / np.maximum(mu_range[1] - mu_range[0], epsilon)
        b_mu = -2 * (mu_range[0] / np.maximum(mu_range[1] - mu_range[0], epsilon)) - 1

    A_time = 1 / np.array([time_range[1] - time_range[0]])
    b_time = -np.array([(time_range[0] / (time_range[1] - time_range[0]))])

    
    A_mu_t = torch.tensor(
        np.diag(np.concatenate((A_mu, A_time))),
        requires_grad=False,
        dtype=torch.float32,
    )
    b_mu_t = torch.tensor(
        np.concatenate((b_mu, b_time)), requires_grad=False, dtype=torch.float32
    )

    return (A_snap, b_snap, A_mu_t, b_mu_t)


class Dlrom(nn.Module):
    def __init__(
        self,
        encoder: torch.nn,
        decoder: torch.nn,
        blu: torch.nn,
        scaling_matrices: tuple[np.ndarray],
        scaling_mu_range: str,
    ):
        """ """
        super(Dlrom, self).__init__()

        self.A_snap = scaling_matrices[0]
        self.b_snap = scaling_matrices[1]
        self.A_mu_t = scaling_matrices[2]
        self.b_mu_t = scaling_matrices[3]

        self.A_snap_inv = torch.div(1, self.A_snap)
        self.b_snap_tensor = torch.tensor(
            self.b_snap, requires_grad=False, dtype=torch.float32
        )

        self.scaling_mu_range = scaling_mu_range

        self.encoder = encoder
        self.decoder = decoder
        self.dfnn = blu

    def set_forward_mode(self, mode):
        """ """
        if mode == "offline":
            self.forward = self.forward_offline
        elif mode == "online":
            self.forward = self.forward_online
        else:
            print("\nEither offline or online")

    def forward_offline(self, x, device):
        """x = tensor([[u_N], [mu], [[time]]])"""
        u_N = x[0]  # already sclaed by trainer

        tol = 5e-5  
        if u_N.max() - 1 > tol:
            warnings.warn("WARNING: u_N.max() > 1")
            print("WARNING: u_N.max() > 1")
            print(u_N.max())
        if u_N.min() - 0 < -tol:
            warnings.warn("WARNING: u_N.min() < 0")
            print("WARNING: u_N.min() < 0")
            print(u_N.min())

        mu_t_tmp = x[1]
        mu_t = copy.deepcopy(mu_t_tmp)
        mu_t = mu_t @ self.A_mu_t.T + self.b_mu_t.T  # scaling

        if self.scaling_mu_range == "01":
            if mu_t.max() > 1:
                warnings.warn("WARNING: mu_t.max() > 1")
                print("WARNING: mu_t.max() > 1")
            if mu_t.min() < 0:
                warnings.warn("WARNING: mu_t.min() < 0")
                print("WARNING: mu_t.min() < 0")

        if self.scaling_mu_range == "-11":
            if mu_t.max() > 1:
                warnings.warn("WARNING: mu_t.max() > 1")
                print("WARNING: mu_t.max() > 1")
            if mu_t.min() < -1:
                warnings.warn("WARNING: mu_t.min() < -1")
                print("WARNING: mu_t.min() < -1")

        u_n_encoder = self.encoder(
            u_N.to(device)
        )  
        u_n_blu = self.dfnn(mu_t.to(device))
        u_N_enc = self.decoder(u_n_encoder)
        u_N_blu = self.decoder(u_n_blu)

        return u_n_encoder, u_n_blu, u_N_enc, u_N_blu

    def forward_online(self, mu_t, device):
        """ """
        mu_t = mu_t @ self.A_mu_t.T + self.b_mu_t.T  # scaling

        eps = 1e-8
        if self.scaling_mu_range == "01":
            if mu_t.max() > 1 + eps:
                warnings.warn("WARNING: mu_t.max() > 1")
                print("WARNING: mu_t.max() > 1")
            if mu_t.min() < 0 - eps:
                warnings.warn("WARNING: mu_t.min() < 0")
                print("WARNING: mu_t.min() < 0")

        if self.scaling_mu_range == "-11":
            if mu_t.max() > 1:
                warnings.warn("WARNING: mu_t.max() > 1")
                print("WARNING: mu_t.max() > 1")
            if mu_t.min() < -1:
                warnings.warn("WARNING: mu_t.min() < -1")
                print("WARNING: mu_t.min() < -1")

        u_n_blu = self.dfnn(mu_t.to(device))

        u_N_decoder = torch.mul(
            (self.decoder(u_n_blu) - self.b_snap_tensor.to(device)),
            self.A_snap_inv.T.to(device),
        )  # scaling to original range

        return u_N_decoder


class GenericDataset(Dataset):
    """ """

    def __init__(self, indeces_mu, data_folder, var_name="solution"):
        """
        """
        self.data_folder = data_folder
        self.var_name = var_name
        self.indeces_mu = indeces_mu

        self.idx_cumulative = index_utils.index_cumulative(data_folder)

        idx_cumulative_hemmed = np.array([-1, *self.idx_cumulative])
        self.indeces_dataset = (
            np.arange(
                idx_cumulative_hemmed[indeces_mu[0]],
                idx_cumulative_hemmed[indeces_mu[-1] + 1],
            )
            + 1
        )  

        self.length = self.indeces_dataset.shape[0]

    def __len__(self):
        """ """
        return self.length

    def __getitem__(self, index):
        """ """
        idx = self.indeces_dataset[index]
        idx_mu, idx_dt = index_utils.index_map(idx, self.idx_cumulative)
        time = index_utils.get_time_from_indeces(self.data_folder, idx_mu, idx_dt)

        try:
            snap = np.load(
                self.data_folder
                + "/"
                + str(idx_mu)
                + "/"
                + self.var_name
                + "_"
                + str(time[0])
                + ".npy"
            )
        except FileNotFoundError:
            snap = np.load(
                self.data_folder
                + "/"
                + str(idx_mu)
                + "/"
                + self.var_name
                + "_%.10f" % time
                + ".npy"
            )

        snap = torch.tensor(
            snap, dtype=torch.float32
        )  

        param = torch.tensor(
            np.load(self.data_folder + "/mu_param_" + str(idx_mu) + ".npy")[
                [0, 1, 2, 3, 5]
            ],  
            dtype=torch.float32,
        )
        time = torch.tensor(time, dtype=torch.float32)
        return snap, torch.hstack((param, time)), idx_mu


class Trainer:
    """ """

    def __init__(
        self,
        NN,
        TrainingDataset,
        ValidationDataset,
        scaling_matrices,
        training_batch_size,
        lr,
        epochs,
        alpha_1,
        alpha_2,
        alpha_3,
        alpha_4,
        device_training,
        device_test,
        device_validation,
    ):
        """ """
        self.device_training = device_training  # may be useful to separate the devices in case you run out of memory
        self.device_test = device_test
        self.device_validation = device_validation

        self.training_data = TrainingDataset
        self.validation_data = ValidationDataset

        self.train_dataloader = DataLoader(
            self.training_data,
            batch_size=training_batch_size,
            shuffle=True,
        )
        self.validation_dataloader = DataLoader(self.validation_data, batch_size=1)

        self.model = NN

        self.A_snap = scaling_matrices[0]
        self.b_snap = scaling_matrices[1]
        self.A_mu_t = scaling_matrices[2]
        self.b_mu_t = scaling_matrices[3]

        self.loss_mse = nn.MSELoss(reduction="mean")
        self.loss_l1 = nn.L1Loss(reduction="mean")
        self.alpha_1 = alpha_1  
        self.alpha_2 = alpha_2
        self.alpha_3 = alpha_3
        self.alpha_4 = alpha_4
        self.weight_regularization = 0.0001
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, self.lr_lambda
        )
        self.epochs = epochs

        self.num_updates = 0

        self.normal_area = np.load(
            "./data/mech/0/normal_area.npy"
        )  

    @staticmethod
    def lr_lambda(epochs):
        """scaling factor"""
        if epochs < 500:
            return 1
        if epochs > 1000:
            return 0.05
        else:
            return 0.5

    def reshape_fortran(self, x, shape):
        """ """
        if len(x.shape) > 0:
            x = x.permute(*reversed(range(len(x.shape))))
        return x.reshape(*reversed(shape)).permute(*reversed(range(len(shape))))

    def loss_fn(
        self,
        u_n_enc,
        u_n_blu,
        u_N_enc,
        u_N_blu,
        u_N,
        traction_fom=None,
        traction_nn=None,
    ):
        """ """
        
        # standard losses: --------------------------------------
        l_1 = self.alpha_1 * self.loss_mse(
            u_n_enc.clone().detach(), u_n_blu
        )  # * size_ratio

        l_2 = self.alpha_2 * self.loss_mse(u_n_enc, u_n_blu)  # * size_ratio

        l_3 = self.alpha_3 * self.loss_mse(u_N_enc, u_N)

        l_4 = self.alpha_4 * self.loss_mse(u_N_blu, u_N)

    
        regularization_l1_norm = self.weight_regularization * np.sum(
            param.abs().sum() / torch.numel(param) for param in self.model.parameters()
        )
        losses_components = np.array(
            [  
                l_1.item(),
                l_2.item(),
                l_3.item(),
                l_4.item(),
                regularization_l1_norm.item(),
            ]
        )
        self.num_losses = len(losses_components)
        return l_1 + l_2 + l_3 + l_4 + regularization_l1_norm, losses_components

    def train(
        self,
        save_folder,
        validate_every_n_iter,
    ):
        """ """
        loss_ave_list = np.array([])
        loss_ave_validation_list = np.array([])
        loss_components_ave = None
        loss_components_ave_validation = None

        for t in np.arange(self.epochs) + 1:
            print(f"\nEpoch {t}-------------------------------")
            loss_ave_one_epoch, loss_components_ave_one_epoch = (
                self.single_training_iteration()
            )

            if loss_components_ave is None:
                loss_components_ave = loss_components_ave_one_epoch
            else:
                loss_components_ave = np.vstack(
                    (loss_components_ave, loss_components_ave_one_epoch)
                )

            loss_ave_list = np.append(loss_ave_list, loss_ave_one_epoch)
            self.scheduler.step()
            print("lr = ", self.scheduler.get_lr())

            # Validation:
            if (t - 1) % validate_every_n_iter == 0:
                losses_validation, loss_components_list = (
                    self.loss_on_minibatches_and_update(
                        self.validation_dataloader, back_propagation=False
                    )
                )
                loss_ave = losses_validation.sum() / losses_validation.shape[0]

                loss_ave_validation_list = np.append(
                    loss_ave_validation_list, loss_ave  
                )

                if loss_components_ave_validation is None:
                    loss_components_ave_validation = (
                        np.sum(loss_components_list, axis=0)
                        / loss_components_list.shape[0]
                    )
                else:
                    loss_components_ave_validation = np.vstack(
                        (
                            loss_components_ave_validation,
                            np.sum(loss_components_list, axis=0)
                            / loss_components_list.shape[0],
                        )
                    )

                print("validation loss_ave = ", loss_ave)

                torch.save(self.model, save_folder + "/model_trained.pth")
                np.savetxt(save_folder + "/loss_ave_list", loss_ave_list)
                np.savetxt(
                    save_folder + "/loss_ave_validation_list", loss_ave_validation_list
                )
                np.savetxt(
                    save_folder + "/loss_components_ave_list", loss_components_ave
                )
                np.savetxt(
                    save_folder + "/loss_components_ave_validation_list",
                    loss_components_ave_validation,
                )
                np.savetxt(
                    save_folder + "/NUM_UPDATES_TMP", np.array([self.num_updates])
                )

        torch.save(self.model, save_folder + "/model_trained.pth")  # it uses pickle
        np.savetxt(save_folder + "/loss_ave_list", loss_ave_list)
        np.savetxt(save_folder + "/loss_ave_validation_list", loss_ave_validation_list)
        np.savetxt(save_folder + "/loss_components_ave_list", loss_components_ave)
        np.savetxt(
            save_folder + "/loss_components_ave_validation_list",
            loss_components_ave_validation,
        )
        np.savetxt(save_folder + "/NUM_UPDATES_TMP", np.array([self.num_updates]))

    def single_training_iteration(self):
        """ """
        self.model.to(
            self.device_training
        )  
        self.model.train()

        loss_list, loss_components_list = self.loss_on_minibatches_and_update(
            self.train_dataloader, back_propagation=True
        )

        return (
            loss_list.sum() / loss_list.shape[0],
            loss_components_list.sum(axis=0) / loss_list.shape[0],
        )

    def loss_on_minibatches_and_update(self, dataloader, back_propagation):
        """
        x: list[torch.Tensor]. x = [snap, mu_time, idx_mu]
        """
        loss_list = np.array([])
        loss_components_list = None

        for _, x in enumerate(dataloader):
            indeces_mu = x[2]
            x = x[0:2]
            xx = copy.deepcopy(
                x
            )  

            # rescaling
            snap_scaled = (
                torch.mul(xx[0], self.A_snap) + self.b_snap.T
            )  
            nn_input = [snap_scaled, xx[1]] 

            u_n_encoder, u_n_blu, u_N_enc, u_N_blu = self.model(
                nn_input, self.device_training
            )


            loss, loss_components = self.loss_fn(
                u_n_encoder.to(self.device_training),
                u_n_blu.to(self.device_training),
                u_N_enc.to(self.device_training),
                u_N_blu.to(self.device_training),
                snap_scaled.to(self.device_training),
            )

            loss_list = np.append(loss_list, loss.to("cpu").detach().numpy())

            if loss_components_list is None:
                loss_components_list = loss_components
            else:
                loss_components_list = np.vstack(
                    (loss_components_list, loss_components)
                )

            if back_propagation:
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                self.num_updates += 1

        return loss_list, loss_components_list


    def compute_tractions(self, indeces_mu, times, u_N_blu):
        """
        """
        n_faces = np.load("./data/mech/0/face_area.npy").shape[0]
        batch_size = indeces_mu.shape[0]
        batch_size_traction = int(max(batch_size / 2, 1))  # need to speed up the code
        delta_T_fom_batch = torch.zeros(
            (batch_size_traction, 3 * n_faces), dtype=torch.float32
        )
        delta_T_nn_batch = torch.zeros(
            (batch_size_traction, 3 * n_faces), dtype=torch.float32
        )

        arguments = []
        for i, idx_mu in enumerate(
            indeces_mu[:batch_size_traction]
        ):
            arguments.append((i, idx_mu, u_N_blu.to("cpu")[i], times[i]))

        with ThreadPoolExecutor() as executor:
            out_executor = executor.map(load_data, arguments)

        for i, tractions in enumerate(out_executor):
            delta_T_fom_batch[i], delta_T_nn_batch[i] = tractions[0], tractions[1]

        return delta_T_fom_batch, delta_T_nn_batch


###########################################################################################
# some summary functions
###########################################################################################


def create_pytorch_datasets(
    data_folder: str,
    training_dataset_id: np.ndarray,
    validation_dataset_id: np.ndarray,
    test_dataset_id: np.ndarray,
    var_name="solution",
):
    """ """
    torch.manual_seed(2968)
    torch.cuda.manual_seed(2968)

    training_dataset = GenericDataset(
        training_dataset_id, data_folder, var_name=var_name
    )
    validation_dataset = GenericDataset(
        validation_dataset_id, data_folder, var_name=var_name
    )
    test_dataset = GenericDataset(test_dataset_id, data_folder, var_name=var_name)

    return training_dataset, validation_dataset, test_dataset


def train_neural_network(
    results_folder,
    nn,
    training_dataset,
    validation_dataset,
    scaling_matrices,
    training_batch_size,
    epochs,
    lr,
    alpha_1,
    alpha_2,
    alpha_3,
    alpha_4,
    device_training="cuda",
    device_test="cuda",
    device_validation="cuda",
    trainer_class=Trainer,
):
    """ """

    validate_every_n_iter = 10

    trainer = trainer_class(
        # data_folder,
        nn,
        training_dataset,
        validation_dataset,
        scaling_matrices,
        training_batch_size,
        lr,
        epochs,
        alpha_1,
        alpha_2,
        alpha_3,
        alpha_4,
        device_training,
        device_test,
        device_validation,
    )

    tic = time_package.time()

    trainer.train(
        save_folder=results_folder,
        validate_every_n_iter=validate_every_n_iter,
    )
    toc = time_package.time()
    np.savetxt(results_folder + "/total_trainig_time", np.array([toc - tic]))

    print(
        "\n\n\n NN HAS BEEN TRAINED ---------------------------------------- \n\n\n\n\n"
    )


def test_trained_neural_network(
    data_folder_root, data_folder, results_folder, test_dataset, n_eval_pts
):
    """ """
    nn = torch.load(results_folder + "/model_trained.pth")
    nn.eval()
    nn.set_forward_mode("online")

    print("computing relative error...")
    misc.evaluate_on_dataset_nn(
        data_folder_root,
        data_folder,
        results_folder,
        nn,
        test_dataset,
        norm_type="relative",
        n_eval_pts=n_eval_pts,
    )

    print("computing integrated error...")
    misc.evaluate_on_dataset_nn(
        data_folder_root,
        data_folder,
        results_folder,
        nn,
        test_dataset,
        norm_type="integrated",
        n_eval_pts=n_eval_pts,
    )

    print(
        "computing relative_area (or absolute area? lets call it just area) error ..."
    )
    misc.evaluate_on_dataset_nn(
        data_folder_root,
        data_folder,
        results_folder,
        nn,
        test_dataset,
        norm_type="area",
        n_eval_pts=n_eval_pts,
    )

    print("computing rmse...")
    misc.evaluate_on_dataset_nn(
        data_folder_root,
        data_folder,
        results_folder,
        nn,
        test_dataset,
        norm_type="rmse",
        n_eval_pts=n_eval_pts,
    )

