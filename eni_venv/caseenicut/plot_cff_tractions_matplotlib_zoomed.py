import os 
import sys
import pdb

import csv
from collections import defaultdict
import numpy as np
import matplotlib 
import matplotlib.pyplot as plt


os.system("clear")

plt.rc("text", usetex=True)
plt.rc("font", family="serif")
plt.rc("font", size=18)
params = {
    "text.latex.preamble": r"\usepackage{bm}\usepackage{amsmath}\usepackage{mathrsfs}"
}
plt.rcParams.update(params)
matplotlib.rcParams["axes.linewidth"] = 1.5


def load_csv(csv_path):
    """ """
    data = defaultdict(list)

    with open(csv_path, newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            for key, value in row.items():
                try:
                    data[key].append(float(value))  
                except ValueError:
                    data[key].append(value)        

    return data


def plot_data(arc, variable_list, labels, x_label, colors, markers, linestyles, pdf_name):
    """ """
    fig, ax = plt.subplots(figsize=(3,6))

    for i, variable in enumerate(variable_list):
        ax.plot(variable, arc, color=colors[i], marker=markers[i], markersize=2,
                 linestyle=linestyles[i], linewidth=1.8, label=labels[i])

    ax.invert_yaxis()
    ax.set_xlabel(x_label)
    # ax.set_ylabel("arc length [m]")
    ax.set_ylabel("z [m]")
    # ax.set_yticklabels([])
    # ax.tick_params(axis='y', labelleft=False)
    ax.locator_params(axis='x', nbins=4)
    ax.legend(fontsize=16)

    fig.savefig(pdf_name, bbox_inches="tight")
    os.system("pdfcrop " + pdf_name + " " + pdf_name)





start = 500
end = 700
csv_path = "./results/data_fom_cff_bar.csv"
data = load_csv(csv_path)
arc = np.array(data["arc_length"])[start:end]
cff_fom = np.array(data["cff bar fom"])[start:end]

arc = arc * np.cos(15*np.pi/180) # this is Z as in figures in paper

print("arc[0] = ", arc[0])
print("arc[-1] = ", arc[-1])



csv_path = "./results/data_fom_T_n.csv"
T_n_fom = np.array(load_csv(csv_path)["- T n kN fom"])[start:end] / 100 # these are not tractions in newton

csv_path = "./results/data_fom_T_t.csv"
T_t_fom = np.array(load_csv(csv_path)["T t kN"])[start:end] / 100


csv_path = "./results/data_rom_cff_bar.csv"
cff_rom = np.array(load_csv(csv_path)["CFF bar"])[start:end]

csv_path = "./results/data_rom_T_n.csv"
T_n_rom = np.array(load_csv(csv_path)["minus_T_out_of_plane_signed_nn bar"])[start:end] / 100

csv_path = "./results/data_rom_T_t.csv"
T_t_rom = np.array(load_csv(csv_path)["T t kN"])[start:end] / 100


csv_path = "./results/data_rom_T_t_FOM-ROM.csv"
T_t_fom_rom = np.array(load_csv(csv_path)["Delta T t kN FOM-ROM"])[start:end] / 100



variable_list = [cff_fom, cff_rom]
labels = ["$\Delta$CFF-FOM", "$\Delta$CFF-ROM"]
x_label = "[bar]"
colors = [[0,0,0], [0.42,0.8,0.14]]
# linestyles = ["-", (0,(4,2))]
linestyles = ["-", "--"]
markers = ["", ""]
plot_data(arc, variable_list, labels, x_label, colors, markers, linestyles,  "./results/arc_cff.pdf")

# difference D \Delta CFF:
variable_list = [cff_fom - cff_rom]
labels = ["$D\Delta$CFF" ]
x_label = "[bar]"
colors = [[0,0,0]]
linestyles = ["-"]
markers = [""]
plot_data(arc, variable_list, labels, x_label, colors, markers, linestyles,  "./results/arc_cff_difference.pdf")



variable_list = [T_n_fom, T_n_rom]
labels = ["$\|\sigma^n\|$-FOM", "$\|\sigma^n\|$-ROM"]
x_label = "[bar]"
colors = [[0,0,0], [0.42,0.8,0.14]]
linestyles = ["-", "--"]
markers = ["", ""]
plot_data(arc, variable_list, labels, x_label, colors,  markers, linestyles, "./results/arc_T_n.pdf")

variable_list = [np.abs(T_n_fom-T_n_rom)]
labels = ["$\|D\Delta\sigma^n\|$"]
x_label = "[bar]"
colors = [[0,0,0]]
linestyles = ["-"]
markers = [""]
plot_data(arc, variable_list, labels, x_label, colors,  markers, linestyles, "./results/arc_T_n_difference.pdf")


variable_list = [T_t_fom, T_t_rom]
labels = ["$\|\sigma^t\|$-FOM", "$\|\sigma^t\|$-ROM"]
x_label = "[bar]"
colors = [[0,0,0], [0.42,0.8,0.14]]
linestyles = ["-", "--"]
markers = ["", ""]
plot_data(arc, variable_list, labels, x_label, colors, markers, linestyles, "./results/arc_T_t.pdf")

variable_list = [T_t_fom_rom]
labels = ["$\|D\Delta\sigma^t\|$"]
x_label = "[bar]"
colors = [[0,0,0]]
linestyles = ["-"]
markers = [""]
plot_data(arc, variable_list, labels, x_label, colors, markers, linestyles, "./results/arc_T_t_difference.pdf")







print("\nDone!")