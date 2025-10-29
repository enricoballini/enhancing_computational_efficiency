import os 
import pdb

import csv
from collections import defaultdict
import numpy as np
import matplotlib 
import matplotlib.pyplot as plt

from paraview.simple import *


os.system("clear")

# make csv from paraview: -------------------------------------------------------------------

input_folder = "./results/mech/"
output_folder = "./results/"
dataset_id = range(800,900)

line_start = [585.509521484375, 500, 0]  
line_end = [1026.3270263671875, 500, 2500]    
num_points = 1000        

variables_to_export = [
    # "data_fom_T_n",
    # "data_fom_T_t",
    "data_rom_cff_bar",
    # "data_rom_T_n",
    # "data_rom_T_t"
]

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

for idx in dataset_id:
    vtu_file = os.path.join(input_folder, f"{idx}/sd_fract_2_7305.0.vtu")
    
    if not os.path.exists(vtu_file):
        print(f"File not found: {vtu_file}, skipping.")
        continue

    print(f"Processing {vtu_file}...")

    data = XMLUnstructuredGridReader(FileName=[vtu_file])
    UpdatePipeline()

    plot_line = PlotOverLine(Input=data)
    plot_line.Point1 = line_start
    plot_line.Point2 = line_end
    plot_line.Resolution = num_points
    UpdatePipeline()

    display = Show(plot_line)
    display.SeriesVisibility = variables_to_export
    UpdatePipeline()

    csv_filename = os.path.join(output_folder, f"{idx}_line.csv")
    SaveData(csv_filename, proxy=plot_line)
    print(f"Saved CSV: {csv_filename}")




# plot: ----------------------------------------------------------------------------------------------------------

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
        if i == 0:
            ax.plot(variable, arc, color=colors[i], marker=markers[i], markersize=2,
                    linestyle=linestyles[i], linewidth=0.1, label=labels[i])
        else:
            ax.plot(variable, arc, color=colors[i], marker=markers[i], markersize=2,
                    linestyle=linestyles[i], linewidth=0.1, label=None)  # or label='_nolegend_'

    ax.invert_yaxis()
    ax.set_xlabel(x_label)
    ax.set_ylabel("z [m]")
    ax.locator_params(axis='x', nbins=4)
    ax.legend(fontsize=16)  

    fig.savefig(pdf_name, bbox_inches="tight")
    # --margins "<left> <top> <right> <bottom>"
    os.system("pdfcrop --margins '-60 0 0 0' " + pdf_name + " " + pdf_name)





start = 500
end = 700
csv_path = "./results/data_fom_cff_bar.csv"
data = load_csv(csv_path)
arc = np.array(data["arc_length"])[start:end]
cff_fom = np.array(data["cff bar fom"])[start:end]

arc = arc * np.cos(15*np.pi/180) # this is Z as in figures in paper

print("arc[0] = ", arc[0])
print("arc[-1] = ", arc[-1])


dataset_id = np.arange(800,900)

# template:
cff_rom_tmp = np.array(load_csv("./results/800_line.csv")["cff"])[start:end]

cff_matrix = np.zeros((dataset_id.shape[0], cff_rom_tmp.shape[0]))

for ii, idx in enumerate(dataset_id):
    cff_matrix[ii] = np.array(load_csv(f"./results/{idx}_line.csv")["cff"])[start:end] / 1e5 # bar


labels = ["$\Delta$CFF-FOM"]*dataset_id.shape[0]
x_label = "[bar]"
colors = [[0,0,0]]*dataset_id.shape[0]
linestyles = ["-"]*dataset_id.shape[0]
markers = [""]*dataset_id.shape[0]

plot_data(arc, cff_matrix, labels, x_label, colors, markers, linestyles,  "./results/arc_cff_variability.pdf")





print("\nDone!")