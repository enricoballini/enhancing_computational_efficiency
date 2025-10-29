import sys
import os
import pdb
import cProfile
import tracemalloc
import pstats
import io
import time

import numpy as np

"""
"""

sys.path.append("../../mypythonmodulescut")
sys.path.append("../../../mypythonmodulescut")

from nnrom.dlromode import offline_ode
from nnrom.dlrom import offline
import model_fom_case_eni
import read_unrst

os.system("clear")


"""
"""
print("\n THIS IS MAIN MECH, to be run after main_fluid.py \n")


# folder preparation:
data_folder_root = "./data"
results_folder_root = "./results"

os.system("mkdir -p " + results_folder_root)

test_dataset_id = np.loadtxt(data_folder_root + "/test_dataset_id")
num_snap_to_generate = test_dataset_id[-1] + 1

# data generation:
model_fom = model_fom_case_eni.ModelCaseEni(data_folder_root, data_folder_root)

offline_data_class = offline.OfflineComputations(data_folder_root)

t1 = time.time()
idx_to_generate = np.arange(0, num_snap_to_generate, dtype=np.int32)

print("going to generate snapshots")
offline_data_class.generate_snapshots_no_python_mech(model_fom, idx_to_generate) 

print("\n\n\n\n\n Done!\n\n\n")
