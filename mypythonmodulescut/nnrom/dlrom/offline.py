import numpy as np
import warnings
import chaospy
import multiprocessing as mp
import subprocess
from matplotlib import pyplot as plt

import pickle
import time

from ..utils.timing import _cronometer

import pdb
import os
import copy


"""

"""

np.set_printoptions(precision=8)


class OfflineComputations:
    """ """

    def __init__(self, data_folder):
        """ """
        self.data_folder = data_folder
        
    def remove_all_data(self):
        """ """
        os.system("rm -r " + self.data_folder)

    def create_clean_folder(self, data_folder, idx_mu):
        """ """
        pass 
    
    def sample_parameters(
        self,
        num_snap_to_generate,
        mu_param_ranges,
        seed,
        distribution,
        rtol=1e-10,
        atol=1e-3,
    ):
       
        @staticmethod
        def parameters_generator(
            min_val, max_val, shape, num_snap_to_generate, seed, distribution
        ):
            """
            -useless min max here, I have to scale afterwards
            """

            if distribution == "uniform":
                bit_generator = np.random.default_rng(seed)
                _mu_params = bit_generator.uniform(
                    min_val,
                    max_val,
                    (num_snap_to_generate, shape),
                )


            if distribution == "halton":
                dim = shape
                _mu_params = chaospy.create_halton_samples(
                    num_snap_to_generate, dim=dim, burnin=-1
                ).T


            if distribution == "sobol":
                dim = shape
                _mu_params = chaospy.create_sobol_samples(
                    num_snap_to_generate, dim, seed=seed
                ).T

            if distribution == "latin":
                dim = shape
                _mu_params = chaospy.create_latin_hypercube_samples(
                    num_snap_to_generate, dim=dim
                ).T
                
            return _mu_params

        @staticmethod
        def check_uniqueness(_mu_params, rtol, atol):
            """ """
            i_list = range(_mu_params.shape[0])
            j_list = range(_mu_params.shape[0])
            check = True

            for i in i_list:
                for j in j_list:
                    if i == j:
                        pass
                    else:
                        if np.allclose(
                            _mu_params[i],
                            _mu_params[j],
                            rtol=rtol,
                            atol=atol,
                        ):
                            warnings.warn(
                                "--------- WARNING: parameters too similar ------------"
                            )
                            print(
                                "\ni = ",
                                i,
                                "j = ",
                                j,
                                "\nmu_params[i] = ",
                                _mu_params[i],
                                "_mu_params[j] = ",
                                _mu_params[j],
                            )
                            print("I'm about to regenerate the params...")
                            check = False
            return check

        @staticmethod
        def linear_transformation_parameters(
            _mu_params, mu_param_ranges, min_val, max_val
        ):
            """ """
            # linear transofrmation from [-1, 1] to [min_val, max_val]:
            for i in np.arange(mu_param_ranges.shape[1]):
                _mu_params[:, i] = mu_param_ranges[0][i] + (
                    _mu_params[:, i] - min_val
                ) / (max_val - min_val) * (
                    mu_param_ranges[1][i] - mu_param_ranges[0][i]
                )
            return _mu_params

        min_val = 0  
        max_val = 1

        check = False
        it = 1
        it_max = 10  
        while (
            check == False and it < it_max
        ):  
            _mu_params = parameters_generator(
                min_val,
                max_val,
                mu_param_ranges.shape[1],
                num_snap_to_generate,
                seed,
                distribution,
            )
            check = check_uniqueness(_mu_params, rtol, atol)
            it += 1
        if it == it_max:
            raise NotImplementedError(
                "you are unlucky, regenerate the mu parameters"
            )  

        _mu_params_scaled = linear_transformation_parameters(
            _mu_params, mu_param_ranges, min_val, max_val
        )

        self._save_mu_parameter(_mu_params_scaled)

    def _save_mu_parameter(self, _mu_params, format="npy"):
        """ """
        if format == "numpy_savetxt":
            for index in np.arange(_mu_params.shape[0]):
                filename = self.data_folder + "/mu_param_" + str(index)
                np.savetxt(filename, _mu_params[index])

        if format == "npy":
            for index in np.arange(_mu_params.shape[0]):
                filename = self.data_folder + "/mu_param_" + str(index)
                np.save(filename, _mu_params[index])

        else:
            print("TODO: save param in other format")

    def generate_snapshots(
        self,
        model,
        snap_to_generate_id: np.array,
        n_proc: int,
        verbose: bool = True,
    ):
        """ this fcn is optimal if you run the data generation on a computer or single node """

        def one_step(
            self, model, _mu_params, index_list, data_folder
        ):  
            """ """
            print(
                "process ",
                os.getpid(),
                " started. It will genarete snapshots number ",
                index_list,
            )

            for i in np.arange(index_list.shape[0]):
                print("snap number: ", index_list[i])

                self.create_clean_folder(data_folder, index_list[i])

                data_folder_mu = data_folder + "/" + str(index_list[i])
                model.run_one_simulation(
                    index_list[i],
                    _mu_params[index_list[i]],
                )

        tmp = np.load(
                self.data_folder + "/mu_param_" + str(snap_to_generate_id[0]) + ".npy"
            )
        _mu_params = [np.zeros(tmp.shape)] * (snap_to_generate_id[-1] + 1)


        for i, snap_id in enumerate(snap_to_generate_id):
            _mu_params[snap_id] = np.load(
                self.data_folder + "/mu_param_" + str(snap_id) + ".npy"
            )

        _mu_params = np.array(_mu_params)  

        index_container = np.array_split(snap_to_generate_id, n_proc)

        proc_list = [None] * n_proc
        for ii, proc_id in enumerate(np.arange(n_proc)):
            proc_list[ii] = mp.Process(
                target=one_step,
                args=(
                    self,
                    model,
                    _mu_params,
                    index_container[proc_id],
                    self.data_folder,
                    
                ),
            )
            proc_list[ii].start()
            time.sleep(0.5)

        for proc in proc_list:
            proc.join()

    def generate_snapshots_no_python(
        self,
        model,
        snap_to_generate_id: np.array,
    ):
        """
        - the parallelization is up to the user...
        """

        for idx_mu in snap_to_generate_id:
            print("snap number: ", idx_mu)
            data_folder_mu = "./data/fluid/" + str(idx_mu)
            os.system("mkdir " + data_folder_mu)
            mu_param = np.load(self.data_folder + "/mu_param_" + str(idx_mu) + ".npy")
            model.run_one_simulation_no_python(idx_mu, mu_param)

    def generate_snapshots_no_python_mech(
        self,
        model,
        snap_to_generate_id: np.array,
    ):
        """
       
        """


        for idx_mu in snap_to_generate_id:
            n_jobs = self.get_job_count("ext2047799") # HARDCODED

            if n_jobs < 10 * 48/5: # HARDCODED # I want to saturate 10 nodes of queue echelon_low
                print("snap number: ", idx_mu)
                data_folder_mu = "./data/mech/" + str(idx_mu)
                os.system("mkdir " + data_folder_mu)
                mu_param = np.load(self.data_folder + "/mu_param_" + str(idx_mu) + ".npy")
                model.run_one_simulation_no_python_mech(idx_mu, mu_param)
            print("waiting before submitting another job...")
            time.sleep(60)


    def get_job_count(self, username):
        """
        - coded for PBS 2019
        """
        try:
            result = subprocess.run(['qstat', '-u', username], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            
            if result.returncode != 0:
                print(f"Error running qstat: {result.stderr}")
                return 0
            
            output_lines = result.stdout.split('\n')
            job_lines = output_lines[5:-1]  # Assuming the first 5 lines are headers and last one is empty
            job_count = len([line for line in job_lines if line.strip() != ''])
            return job_count
        
        except Exception as e:
            print(f"An error occurred: {e}")
            return 0

