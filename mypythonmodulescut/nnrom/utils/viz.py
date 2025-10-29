import os
import sys
import time
import pdb
import copy

import numpy as np
import matplotlib
from matplotlib import pyplot as plt

from .. import minipp as pp


def create_vtu_for_figure_nn(model_fom, data_folder, results_folder, idx_mu_to_plot):
    """ """

    import torch

    nn = torch.load(results_folder + "/model_trained.pth")
    nn.eval()
    nn.set_forward_mode("online")
    nn.to("cuda")

    save_folder = results_folder + "/visualization"
    os.system("rm -r " + save_folder)
    os.system("mkdir " + save_folder)

    for idx_mu in idx_mu_to_plot:
        os.system("mkdir " + results_folder + "/" + str(idx_mu))

        mu_param = np.load(data_folder + "/mu_param_" + str(idx_mu) + ".npy")
        times = np.round(
            np.loadtxt(data_folder + "/" + str(idx_mu) + "/TIMES"), decimals=8
        )

        specific_model_fom, _ = model_fom.specific_pp_model(
            results_folder, mu_param, idx_mu
        )
        specific_model_fom.prepare_model_for_visualization()

        if isinstance(
            specific_model_fom.mdg, pp.Grid
        ):  
            exporter = pp.Exporter(
                specific_model_fom.mdg,
                file_name="sol_reconstructed_nn_" + str(idx_mu),
                folder_name=save_folder + "/" + str(idx_mu),
            )

        for time in times:
            mu_t = torch.tensor(np.hstack((mu_param, time)), dtype=torch.float32)
            sol_reconstructed = nn(mu_t, device="cuda").to("cpu").detach().numpy()

            if isinstance(
                specific_model_fom.mdg, pp.Grid
            ):  
                exporter.write_vtu(
                    [("sol_reconstructed_nn_" + str(idx_mu), sol_reconstructed)],
                    time_step=time,
                )

            else:
                specific_model_fom.equation_system.set_variable_values(
                    values=sol_reconstructed, time_step_index=0, additive=False
                )
                specific_model_fom.save_data_time_step_time(time)

        if isinstance(
            specific_model_fom.mdg, pp.Grid
        ):  
            exporter.write_pvd(times)


def create_vtu_for_figure_nn_simply(
    model_fom_class, data_folder_root, results_folder, idx_mu_to_plot
):
    """
    """
    import torch

    sys.path.append("../")
    import porepy

    nn = torch.load(results_folder + "/model_trained.pth")
    nn.eval()
    nn.set_forward_mode("online")
    nn.to("cuda")

    for idx_mu in idx_mu_to_plot:
        print(idx_mu)
        os.system("mkdir " + results_folder + "/" + str(idx_mu))

        mu_param = np.load(data_folder_root + "/mu_param_" + str(idx_mu) + ".npy")[
            [0, 1, 2, 3, 5]
        ]
        times = np.round(
            np.loadtxt(data_folder_root + "/TIMES_MECH"), decimals=8
        )  
        model_fom = model_fom_class()
        model_fom.mu_param = mu_param
        model_fom.echelon_pressure = "force_fake"  # we dont use it
        model_fom.save_folder = "./results/nn/" + str(idx_mu)
        model_fom.exporter_folder = "./results/nn/" + str(idx_mu)
        model_fom.subscript = ""
        model_fom.nu = 0.25  
        model_fom.mrst_folder = "./data"
        print("before prepare model for visualization")
        model_fom.prepare_model_for_visualization()
        print("after prepare model for visualization")

        sd = model_fom.mdg.subdomains(dim=3)[0]
        exporter = porepy.Exporter(
            sd, folder_name=results_folder + "/" + str(idx_mu), file_name="data"
        )

        for time in times:
            print("time = ", time)
            mu_t = torch.tensor(np.hstack((mu_param, time)), dtype=torch.float32)
            sol_reconstructed = nn(mu_t, device="cuda").to("cpu").detach().numpy()

            sol_fom = np.load(
                data_folder_root
                + "/mech/"
                + str(idx_mu)
                + "/displacement_"
                + str(time)
                + ".npy"
            )
            exporter.write_vtu(
                [("sol_fom", sol_fom), ("sol_nn", sol_reconstructed)], time_step=time
            )
            exporter.write_pvd()


################################################################################
# plot functions
################################################################################


def plot_loss(
    loss_training_list,
    loss_validation_list,
    save_folder,
    validate_every_n_iter,
    fontsize,
):
    """ """

    plt.rc("text", usetex=True)
    plt.rc("font", family="serif")
    plt.rc("font", size=fontsize)

    params = {"text.latex.preamble": r"\usepackage{bm}\usepackage{amsmath}\usepackage{mathrsfs}"}
    plt.rcParams.update(params)
    matplotlib.rcParams["axes.linewidth"] = 1.5

    fig, ax_1 = plt.subplots()

    for label in ax_1.get_xticklabels() + ax_1.get_yticklabels():
        label.set_fontsize(fontsize)

    num_epochs = loss_validation_list.shape[0]

    idx = np.arange(0, num_epochs * validate_every_n_iter, validate_every_n_iter)
    loss_training_list_pruned = loss_training_list[idx]

    ax_1.plot(
        np.arange(1, num_epochs * validate_every_n_iter + 1, validate_every_n_iter),
        loss_training_list_pruned,
        label="training",
        linestyle="--",
        color="darkorange",
        marker="",
    )
    ax_1.plot(
        np.arange(1, num_epochs * validate_every_n_iter + 1, validate_every_n_iter),
        loss_validation_list,
        label="validation",
        linestyle="-",
        color=[0, 0, 0.0],
        marker="",
    )

    ax_1.set_yscale("log")
    ax_1.set_xlabel("epochs", fontsize=fontsize)
    # ax_1.set_xticks(x_ticks)

    ax_1.grid(linestyle="--", alpha=0.5)

    plt.savefig(
        save_folder + "/loss.pdf",
        dpi=150,
        bbox_inches="tight",
        pad_inches=0.2,
    )

    # legend:
    handles_all, labels_all = [
        (a + b)
        for a, b in zip(
            ax_1.get_legend_handles_labels(), ax_1.get_legend_handles_labels()
        )
    ]

    handles = np.ravel(np.reshape(handles_all[:2], (1, 2)), order="F")
    labels = np.ravel(np.reshape(labels_all[:2], (1, 2)), order="F")
    fig, ax = plt.subplots(figsize=(25, 10))
    for h, l in zip(handles, labels):
        ax.plot(np.zeros(1), label=l)

    ax.legend(
        handles,
        labels,
        fontsize=fontsize,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(-0.1, -0.65),
    )

    filename = save_folder + "/loss_label.pdf"
    fig.savefig(filename, bbox_inches="tight")
    plt.gcf().clear()

    os.system("pdfcrop --margins '0 -800 0 0' " + filename + " " + filename)
    os.system("pdfcrop " + filename + " " + filename)


def plot_loss_components(
    loss_components_training_list,
    loss_components_validation_list,
    loss_names,
    save_folder,
    validate_every_n_iter,
    fontsize,
    colors,
):
    """ """

    plt.rc("text", usetex=True)
    plt.rc("font", family="serif")
    plt.rc("font", size=fontsize)

    params = {
        "text.latex.preamble": r"\usepackage{bm}\usepackage{amsmath}\usepackage{mathrsfs}"
    }
    plt.rcParams.update(params)
    matplotlib.rcParams["axes.linewidth"] = 1.5

    loss_components_training_list = loss_components_training_list.T
    loss_components_validation_list = loss_components_validation_list.T
    n_losses = loss_components_training_list.shape[0]

    fig, ax_1 = plt.subplots()

    for label in ax_1.get_xticklabels() + ax_1.get_yticklabels():
        label.set_fontsize(fontsize)

    num_epochs = loss_components_validation_list.shape[1]

    idx = np.arange(0, num_epochs * validate_every_n_iter, validate_every_n_iter)
    loss_training_list_pruned = loss_components_training_list[:, idx]

    for i in np.arange(n_losses):
        if not colors:
            color = [
                1 * i / (n_losses - 1),
                0.85 * i / (n_losses - 1),
                0.55 * i / (n_losses - 1),
            ]
        else:
            color = colors[i]
        ax_1.plot(
            np.arange(1, num_epochs * validate_every_n_iter + 1, validate_every_n_iter),
            loss_training_list_pruned[i],
            label="training - " + loss_names[i],
            linestyle="--",
            color=color,
            marker="",
        )
        ax_1.plot(
            np.arange(1, num_epochs * validate_every_n_iter + 1, validate_every_n_iter),
            loss_components_validation_list[i],
            label="validation - " + loss_names[i],
            linestyle="-",
            color=color,
            marker="",
        )

    ax_1.set_yscale("log")
    ax_1.set_xlabel("epochs", fontsize=fontsize)
    ax_1.set_ylabel(r"$\mathscr{L}$", fontsize=fontsize)

    # ax_1.set_xticks(x_ticks)

    ax_1.grid(linestyle="--", alpha=0.5)

    plt.savefig(
        save_folder + "/loss_components.pdf",
        dpi=150,
        bbox_inches="tight",
        pad_inches=0.2,
    )

    # legend:
    handles_all, labels_all = [
        (a + b)
        for a, b in zip(
            ax_1.get_legend_handles_labels(), ax_1.get_legend_handles_labels()
        )
    ]

    handles = np.ravel(
        np.reshape(handles_all[: 2 * n_losses], (1, 2 * n_losses)), order="F"
    )
    labels = np.ravel(
        np.reshape(labels_all[: 2 * n_losses], (1, 2 * n_losses)), order="F"
    )
    fig, ax = plt.subplots(figsize=(25, 10))
    for h, l in zip(handles, labels):
        ax.plot(np.zeros(1), label=l)

    ax.legend(
        handles,
        labels,
        fontsize=fontsize,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(-0.1, -0.65),
    )

    filename = save_folder + "/loss_components_label.pdf"
    fig.savefig(filename, bbox_inches="tight")
    plt.gcf().clear()

    os.system("pdfcrop --margins '0 -800 0 0' " + filename + " " + filename)
    os.system("pdfcrop " + filename + " " + filename)


def plot_err_in_time(err_mu_ave, times, var_names, save_folder, fontsize):
    """
    - plot only one error, either abs or relative
    """

    plt.rc("text", usetex=True)
    plt.rc("font", family="serif")
    plt.rc("font", size=fontsize)

    params = {"text.latex.preamble": r"\usepackage{bm}\usepackage{amsmath}"}
    plt.rcParams.update(params)
    matplotlib.rcParams["axes.linewidth"] = 1.5

    for err_mu_ave_var, var_name in zip(err_mu_ave, var_names):
        fig, ax_1 = plt.subplots()

        for label in ax_1.get_xticklabels() + ax_1.get_yticklabels():
            label.set_fontsize(fontsize)

        ax_1.plot(
            times,
            err_mu_ave_var,
            label=var_name,
            linestyle="-",
            color=[0, 0, 0.0],
            marker="",
        )

        ax_1.set_xlabel("time", fontsize=fontsize)

        ax_1.grid(linestyle="--", alpha=0.5)

        plt.savefig(
            save_folder + "/err_" + var_name + "_.pdf",
            dpi=150,
            bbox_inches="tight",
            pad_inches=0.2,
        )

        # legend:
        handles_all, labels_all = [
            (a + b)
            for a, b in zip(
                ax_1.get_legend_handles_labels(), ax_1.get_legend_handles_labels()
            )
        ]

        n = 1
        handles = np.ravel(np.reshape(handles_all[:n], (1, n)), order="F")
        labels = np.ravel(np.reshape(labels_all[:n], (1, n)), order="F")
        fig, ax = plt.subplots(figsize=(25, 10))
        for h, l in zip(handles, labels):
            ax.plot(np.zeros(1), label=l)

        ax.legend(
            handles,
            labels,
            fontsize=fontsize,
            loc="lower center",
            ncol=3,
            bbox_to_anchor=(-0.1, -0.65),
        )

        filename = save_folder + "/err_" + var_name + "_label_.pdf"
        fig.savefig(filename, bbox_inches="tight")
        plt.gcf().clear()

        os.system("pdfcrop --margins '0 -800 0 0' " + filename + " " + filename)
        os.system("pdfcrop " + filename + " " + filename)


def plot_err_in_time_relative_and_absolute(
    err_rel_mu_ave,
    err_abs_mu_ave,
    times,
    var_names,
    save_folder,
    fontsize,
    y_lim,
    x_ticks,
):
    """ """

    plt.rc("text", usetex=True)
    plt.rc("font", family="serif")
    plt.rc("font", size=fontsize)

    params = {"text.latex.preamble": r"\usepackage{bm}\usepackage{amsmath}"}
    plt.rcParams.update(params)
    matplotlib.rcParams["axes.linewidth"] = 1.5

    for err_rel_mu_ave_var, err_abs_mu_ave_var, var_name in zip(
        err_rel_mu_ave, err_abs_mu_ave, var_names
    ):
        fig, ax_1 = plt.subplots()

        for label in ax_1.get_xticklabels() + ax_1.get_yticklabels():
            label.set_fontsize(fontsize)

        ax_1.plot(
            times,
            err_rel_mu_ave_var,
            label=var_name,
            linestyle="-",
            color=[0, 0, 0.0],
            marker="",
        )

        ax_1.plot(
            times,
            err_abs_mu_ave_var,
            label=var_name,
            linestyle="--",
            color=[0, 0, 0.0],
            marker="",
        )

        ax_1.set_ylim(bottom=0, top=y_lim)

        ax_1.set_xlabel("time", fontsize=fontsize)
        ax_1.set_xticks(x_ticks)

        ax_1.grid(linestyle="--", alpha=0.5)

        plt.savefig(
            save_folder + "/err_" + var_name + "_rel_abs.pdf",
            dpi=150,
            bbox_inches="tight",
            pad_inches=0.2,
        )

        # legend:
        handles_all, labels_all = [
            (a + b)
            for a, b in zip(
                ax_1.get_legend_handles_labels(), ax_1.get_legend_handles_labels()
            )
        ]

        n = 2
        handles = np.ravel(np.reshape(handles_all[:n], (1, n)), order="F")
        labels = np.ravel(np.reshape(labels_all[:n], (1, n)), order="F")
        fig, ax = plt.subplots(figsize=(25, 10))
        for h, l in zip(handles, labels):
            ax.plot(np.zeros(1), label=l)

        ax.legend(
            handles,
            labels,
            fontsize=fontsize,
            loc="lower center",
            ncol=3,
            bbox_to_anchor=(-0.1, -0.65),
        )

        filename = save_folder + "/err_" + var_name + "_rel_abs_label.pdf"
        fig.savefig(filename, bbox_inches="tight")
        plt.gcf().clear()

        os.system("pdfcrop --margins '0 -800 0 0' " + filename + " " + filename)
        os.system("pdfcrop " + filename + " " + filename)


##########################################################################################
# timing
#########################################################################################


def plt_boxplot(data_to_load, data_folder, fontsize=16):
    """ """

    plt.rc("text", usetex=True)
    plt.rc("font", family="serif")
    plt.rc("font", size=fontsize)

    params = {"text.latex.preamble": r"\usepackage{bm}\usepackage{amsmath}"}
    plt.rcParams.update(params)
    matplotlib.rcParams["axes.linewidth"] = 1.5

    x = load_np(data_to_load, data_folder)[0]  # in seconds

    fig, ax = plt.subplots()
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontsize(fontsize)
    ax.boxplot(x, sym="")
    ax.set_xticks([])
    # ax.set_xlabel('')
    plt.savefig(
        data_folder + "/boxplot.pdf", dpi=150, bbox_inches="tight", pad_inches=0.2
    )
    # plt.show()

    # mean
    mean = np.sum(x) / x.shape[0]
    print("\nmean = ", mean)


def plt_boxplot_dict(dictionary, save_folder, y_lim_1, y_lim_2, fontsize=16):
    """ """

    plt.rc("text", usetex=True)
    plt.rc("font", family="serif")
    plt.rc("font", size=fontsize)

    params = {"text.latex.preamble": r"\usepackage{bm}\usepackage{amsmath}"}
    plt.rcParams.update(params)
    matplotlib.rcParams["axes.linewidth"] = 1.5

    fig, (ax_1, ax_2) = plt.subplots(2, 1, sharex=True)

    for label in ax_1.get_xticklabels() + ax_1.get_yticklabels():
        label.set_fontsize(fontsize)

    for label in ax_2.get_xticklabels() + ax_2.get_yticklabels():
        label.set_fontsize(fontsize)

    ax_1.boxplot(dictionary.values(), showfliers=False)
    ax_2.boxplot(dictionary.values(), showfliers=False)

    ax_1.set_xticklabels(
        (*dictionary.keys(), *dictionary.keys())
    )  # I'm  writing the labels twice
    # plt.yscale("log")

    ax_1.set_ylim(y_lim_1)
    ax_2.set_ylim(y_lim_2)

    ax_1.spines["bottom"].set_visible(False)
    ax_2.spines["top"].set_visible(False)

    ax_1.xaxis.tick_top()
    ax_1.tick_params(labeltop=False)  # don't put tick labels at the top
    ax_2.xaxis.tick_bottom()

    d = 0.015  #
    kwargs = dict(transform=ax_1.transAxes, color="k", clip_on=False)
    ax_1.plot((-d, +d), (-d, +d), **kwargs)  # top-left diagonal
    ax_1.plot((1 - d, 1 + d), (-d, +d), **kwargs)  # top-right diagonal

    kwargs.update(transform=ax_2.transAxes)  # switch to the bottom axes
    ax_2.plot((-d, +d), (1 - d, 1 + d), **kwargs)  # bottom-left diagonal
    ax_2.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)  # bottom-right diagonal

    plt.savefig(
        save_folder + "/boxplot_all.pdf", dpi=150, bbox_inches="tight", pad_inches=0.2
    )

