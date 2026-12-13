"""
pept_ml.py
----------------------
Author: Binyi Zou
Last Modified: 2023-08-19

PEPT-ML is a machine learning based PEPT method proposed at the University of Birmingham. This module applies the
pipeline of PEPT-ML and provides an option to use optimal hyperparameters.
"""

# pakages
import numpy as np
import pept
from pept.tracking import *
from scipy.interpolate import interp1d
from skopt import gp_minimize
from skopt.space import Real, Integer

class PEPT_ML(object):
    """
    PEPT-ML is a machine learning based PEPT method proposed at the University of Birmingham. This module applies the
    pipeline of PEPT-ML and provides an option to use optimal hyperparameters.

    Attributes:
        lors(numpy.ndarray): The detected line of response.
        sample_size(int): The sample size of stack of the first pass of clustering.
        overlap(int): The overlap of stack of the first pass of clustering.
        max_distance(float): The max distance of cutpoints of the first pass of clustering.
        max_tracers(int): The number of tracers.
        optimization(bool): The option of whether to perform optimization.
        trueData(PointData): The ground truth of the trajectories
        time(float): The total time of the trajectories
        search_param1(list): The searching space for sample size of first pass.
        search_param2(list): The searching space for overlap of first pass.
        search_param3(list): The searching space for max distance of first pass.
        search_param4(list): The searching space for sample size of second pass.
    """
    def __init__(self, lors, sample_size=300, overlap=290,max_distance=0.5, max_tracers=1,optimization=False, trueData=None,time=5*10-4,search_param1=[],search_param2=[],search_param3=[],search_param4=[]):
        """
        Initialized the PEPT_ML instance

        Args:
            lors(numpy.ndarray): The detected line of response.
            sample_size(int): The sample size of stack of the first pass of clustering.
            overlap(int): The overlap of stack of the first pass of clustering.
            max_distance(float): The max distance of cutpoints of the first pass of clustering.
            max_tracers(int): The number of tracers.
            optimization(bool): The option of whether to perform optimization.
            trueData(PointData): The ground truth of the trajectories
            time(float): The total time of the trajectories
            search_param1(list): The searching space for sample size of first pass.
            search_param2(list): The searching space for overlap of first pass.
            search_param3(list): The searching space for max distance of first pass.
            search_param4(list): The searching space for sample size of second pass.

        """
        self.lors=lors
        self.sample_size=sample_size
        self.overlap=overlap
        self.max_distance=max_distance
        self.max_tracers=max_tracers
        self.optimization=optimization
        self.trueData=trueData
        self.time=time
        self.search_param1 = search_param1
        self.search_param2 = search_param2
        self.search_param3 = search_param3
        self.search_param4 = search_param4

    def get_trajectories(self):
        """
        This function gets the trajectories of the tracer. If the optimization option is true, it will apply the
        optimization function to get the optimized hyperparameters to fit the pipe. Otherwise, the default or set
        hyperparameters will be applied.

        Returns:
            PointData: The reconstructed trajectories of the tracer.
        """

        # the case where the option of optimization is false
        if self.optimization==False:
            # transform the lors from numpy to LineData
            line_data = pept.LineData(self.lors)
            # the pipeline of PEPT-ML
            pipe = pept.Pipeline([

                # First pass of clustering
                Stack(sample_size = self.sample_size, overlap = self.overlap),
                Cutpoints(max_distance = self.max_distance),
                HDBSCAN(true_fraction = 0.15, max_tracers = self.max_tracers),
                SplitLabels() + Centroids(error = True),

                # Second pass of clustering
                Stack(sample_size = 30 * self.max_tracers, overlap = 30 * self.max_tracers - 1),
                HDBSCAN(true_fraction = 0.6, max_tracers = self.max_tracers),
                SplitLabels() + Centroids(),
                Stack(),
            ])
            # get the trajectories by fitting the PEPT-ML pipeline
            locs=pipe.fit(line_data)

        # the case where the option of optimization is false
        elif self.optimization == True:
            # get the optimized hyperparameters from opt() function
            sample_size1,overlap1,max_distance,sample_size2=self.opt()
            # transform the lors from numpy to LineData
            line_data = pept.LineData(self.lors)
            # the pipeline of PEPT-ML
            pipe = pept.Pipeline([
                # First pass of clustering
                Stack(sample_size=int(sample_size1), overlap=int(overlap1)),
                Cutpoints(max_distance=max_distance),
                HDBSCAN(true_fraction=0.15, max_tracers=self.max_tracers),
                SplitLabels() + Centroids(error=True),

                # Second pass of clustering
                Stack(sample_size=int(sample_size2 * self.max_tracers), overlap=int(sample_size2 * self.max_tracers) - 1),
                # Stack(),
                HDBSCAN(true_fraction=0.6, max_tracers=self.max_tracers),
                SplitLabels() + Centroids(),
                Stack(),
            ])
            # get the trajectories by fitting the PEPT-ML pipeline
            locs = pipe.fit(line_data)
        return locs

    def optimize_pipeline(self,params):
        """
        This function calculates the root mean squared error of the fitted trajectory with referred parameters by using
        errorCalculation().

        Args:
            params(list): The list of [sample_size1(int), overlap1(int), max_distance(float), sample_size2(int)] from
            the optimization function

        Returns:
            float: The root mean squared error of the fitted trajectory with referred parameters.
        """
        # transform the lors from numpy to LineData
        line_data = pept.LineData(self.lors)
        print(params[0],params[1],params[2],params[3])
        # the pipeline of PEPT-ML
        pipeline_ml_op = pept.Pipeline([
            Stack(sample_size=int(params[0]), overlap=int(params[1])),
            Cutpoints(max_distance=params[2]),
            HDBSCAN(true_fraction=0.15, max_tracers=self.max_tracers),
            SplitLabels() + Centroids(),
            Stack(sample_size=int(params[3] )* self.max_tracers, overlap=int(params[3]) * self.max_tracers - 1),
            HDBSCAN(true_fraction=0.6, max_tracers=self.max_tracers),
            SplitLabels() + Centroids(),
            Stack(),
        ])
        # get fitted trajectory
        pos = pipeline_ml_op.fit(line_data)
        # get the root mean squared error
        rmse=self.errorCalculation(pos)
        return rmse

    def opt(self):
        """
        This function utilizes Bayesian optimization to find the optimal combination of parameters
        to minimize the error of the optimization pipeline.

        Returns:
            (int,int,float,int):A tuple containing the optimal hyperparameter combination (sample_size1,
        overlap1, max_distance, sample_size2).
        """
        # set the searching space for optimization
        space = [
            (self.search_param1[0], self.search_param1[1]),  # sample_size1
            (self.search_param2[0], self.search_param2[1]),  # overlap1
            (self.search_param3[0], self.search_param3[1]),  # max_distance
            (self.search_param4[0], self.search_param4[1]),  # sample_size2

        ]
        # apply gp_minimize to find the optimal hyperparameters which minimize rmse
        result = gp_minimize(self.optimize_pipeline, space, n_calls=20, random_state=42)
        return result.x[0], result.x[1], result.x[2],result.x[3]

    def errorCalculation(self, trackedPath):
        """
        This function calculates the root mean squared error between the reconstructed positions and the ground truth
        using interpolation. The following code is adapted from the errorCalculation function of Mr. Rayhaan Perin's script optimiseTS.py.

        Args:
            trackedPath (PointData): The reconstructed positions of the tracer.

        Returns:
            float: The root mean squared error between the tracked path and the ground truth after interpolation.
        """
        # Interpolate the ground truth data
        fx = interp1d(self.trueData['t'], self.trueData['x'], fill_value="extrapolate")
        fy = interp1d(self.trueData['t'], self.trueData['y'], fill_value="extrapolate")
        fz = interp1d(self.trueData['t'], self.trueData['z'], fill_value="extrapolate")
        # Interpolate the tracked path data
        xInterp = fx(trackedPath['t'])
        yInterp = fy(trackedPath['t'])
        zInterp = fz(trackedPath['t'])
        # Calculate errors in each dimension
        errorX = np.sum(np.abs(xInterp - trackedPath['x'])) / len(xInterp)
        errorY = np.sum(np.abs(yInterp - trackedPath['y'])) / len(xInterp)
        errorZ = np.sum(np.abs(zInterp - trackedPath['z'])) / len(xInterp)
        # Calculate the root mean squared error
        rmse = np.sqrt(errorX ** 2 + errorY ** 2 + errorZ ** 2)
        return rmse
