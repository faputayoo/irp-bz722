"""
pept_bayesian.py
----------------------
Author: Binyi Zou
Last Modified: 2023-08-20

PEPT-Bayesian is a novel PEPT method based on Bayesian inference.
"""
# pakages
import numpy as np
import pymc3 as pm
import pept
from pept.tracking import *
from scipy.stats import gaussian_kde
import random
from tqdm import tqdm
import warnings
import logging

logging.getLogger("pymc3").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")


class PEPT_Bayesian(object):
    """
    This class implements the PEPT-Bayesian algorithm for particle tracking based on Bayesian inference.

    Args:
        lors (list): List of Line of Response (LoR) samples, where each sample is a collection of LoR coordinates.
        sample_size (int): Size of each LoR sample.
        prior_std (array): Standard deviation for the prior distribution of particle positions.
        initial_sample_size (int): sample size when transforming the initial three LoR samples to LineData.
        trajectories (list): List to store the particle trajectories.
        step_size (int): Step size for sliding window sampling.
        sliding_window (bool): Whether to use sliding window for sampling.
    """

    def __init__(self, lors, sample_size, prior_std, initial_sample_size=100, trajectories=[], step_size=0,
                 sliding_window=False):
        """
        Initialized the PEPT_Bayesian instance

        Args:
            lors (list): List of Line of Response (LoR) samples, where each sample is a collection of LoR coordinates.
            sample_size (int): Size of each LoR sample.
            prior_std (array): Standard deviation for the prior distribution of particle positions.
            initial_sample_size (int): sample size when transforming the initial three LoR samples to LineData.
            trajectories (list): List to store the particle trajectories.
            step_size (int): Step size for sliding window sampling.
            sliding_window (bool): Whether to use sliding window for sampling.

        """
        self.lors = lors
        self.sample_size = sample_size
        self.trajectories = trajectories
        self.step_size = step_size
        self.sliding_window = sliding_window
        self.prior_std = prior_std
        self.initial_sample_size = initial_sample_size

    def init_pos(self):
        """
        calculates the particle positions of the first three LoRs samples (with time)

        Returns:
            list: the initial three positions of the particle
        """
        start_idx = 0
        initial_sample = []
        # get initial three samples
        if not self.sliding_window:
            for i in range(3):
                sample = self.lors[start_idx:start_idx + self.sample_size]
                initial_sample.append(pept.LineData(np.array(sample), sample_size=self.initial_sample_size, overlap=0))
                start_idx += self.sample_size
        elif self.sliding_window:
            for i in range(3):
                sample = self.lors[start_idx:start_idx + self.sample_size]
                initial_sample.append(pept.LineData(np.array(sample), sample_size=self.initial_sample_size, overlap=0))
                start_idx += self.step_size
        max_tracers = 1
        initial_pos = []
        # get initial three positions
        # make sure that there are three initial positions
        i=0
        while len(initial_pos)<3:
            pipeline = pept.Pipeline([
                Cutpoints(max_distance=0.5),
                HDBSCAN(true_fraction=0.6, max_tracers=max_tracers),
                SplitLabels() + Centroids(error=False),
                Stack(),
            ])
            if i>=3:
                sample = self.lors[start_idx:start_idx + self.sample_size]
                initial_sample.append(pept.LineData(np.array(sample), sample_size=self.initial_sample_size, overlap=0))
                start_idx+=self.step_size
            pos = pipeline.fit(initial_sample[i])
            if pos.points.shape[0] > 0 and ~np.isnan(pos.points).any():
                initial_pos.append(pos.points[0])
                self.trajectories.append(pos.points[0])
            i=i+1


        return initial_pos

    def calculate_velocity(self, initial_position, final_position, initial_time, final_time):
        """
        Calculate the average velocity during the time of a single sample.

        Args:
        initial_position (array-like): The initial position vector.
        final_position (array-like): The final position vector.
        initial_time (float): The starting time of the sample.
        final_time (float): The ending time of the sample.

        Returns:
        array-like: The calculated velocity vector.
        """
        displacement = np.array(final_position) - np.array(initial_position)
        time_interval = final_time - initial_time
        velocity = displacement / time_interval
        return velocity

    def calculate_acceleration(self, initial_velocity, final_velocity, initial_time, final_time):
        """
        Calculate the average acceleration between two consecutive points.

        Args:
        initial_velocity (array-like): The initial velocity vector.
        final_velocity (array-like): The final velocity vector.
        initial_time (float): The starting time of the interval.
        final_time (float): The ending time of the interval.

        Returns:
        array-like: The calculated acceleration vector.
        """
        velocity_change = np.array(final_velocity) - np.array(initial_velocity)
        time_interval = final_time - initial_time
        acceleration = velocity_change / time_interval
        return acceleration

    def predict_next_position(self, initial_position, initial_velocity, acceleration, time_interval):
        """
        Predicts the next position based on calculated velocity and acceleration.

        Args:
        initial_position (array-like): The initial position vector.
        initial_velocity (array-like): The initial velocity vector.
        acceleration (array-like): The acceleration vector.
        time_interval (float): The time interval.

        Returns:
        array-like: The predicted next position vector.
        """
        next_position = np.array(initial_position) + np.array(initial_velocity) * time_interval + 0.5 * np.array(
            [acceleration[0], acceleration[1], acceleration[2]]) * time_interval ** 2
        return next_position

    def get_prior(self, prior_mean, prior_std, sample):
        """
        Calculate the prior distribution of particle position for a timestep.

        Args:
            prior_mean (array-like): The mean of the predicted position.
            prior_std (array-like or float): The standard deviation of the prior distribution.
            sample (array-like): The next sample.

        Returns:
            array-like: A position randomly sampled from the prior distribution.
        """
        # Calculate velocities and acceleration
        velocity1 = self.calculate_velocity(np.array(self.trajectories)[-3, 1:], np.array(self.trajectories)[-2, 1:],
                                            np.array(self.trajectories)[-3, 0], np.array(self.trajectories)[-2, 0])

        velocity2 = self.calculate_velocity(np.array(self.trajectories)[-2, 1:], np.array(self.trajectories)[-1, 1:],
                                            np.array(self.trajectories)[-2, 0], np.array(self.trajectories)[-1, 0])

        acceleration = self.calculate_acceleration(velocity1, velocity2, np.array(self.trajectories)[-2, 0],
                                                   np.array(self.trajectories)[-1, 0])

        # Calculate time interval and predict next position
        t = np.mean(np.array(sample)[:, 0])
        time_interval = 0.5 * (t - np.array(self.trajectories)[-2, 0])
        x = self.predict_next_position(prior_mean, velocity2, acceleration, time_interval)
        # Generate a position following the prior distribution
        prior = np.random.multivariate_normal(x, prior_std)

        return prior

    def dist(self, x, sample):
        """
        Compute a list of distances between the point x and each Line of Response (LoR) in the sample.

        Parameters:
        x (array-like): The point for which distances are calculated.
        sample (array-like): The LoR sample containing start and end points of each LoR.

        Returns:
        array-like: A list of distances between the point x and each LoR in the sample.
        """
        x_point = np.array(x)
        start_points = np.array([item[1:4] for item in sample])
        end_points = np.array([item[4:] for item in sample])

        # Calculate normalized tangent vector
        norm_diff = np.linalg.norm(end_points - start_points)
        if norm_diff == 0:
            tan_vec = np.zeros_like(end_points - start_points)
        else:
            tan_vec = (end_points - start_points) / norm_diff

        # Calculate signed parallel distance components
        s = np.sum((start_points - x_point) * tan_vec, axis=1)
        t = np.sum((x_point - end_points) * tan_vec, axis=1)

        # Calculate clamped parallel distance
        h = np.maximum.reduce([s, t, [0] * len(sample)])

        # Calculate perpendicular distance component
        c = np.cross(x_point - start_points, tan_vec)
        # Calculate Euclidean distance
        return np.hypot(h, np.linalg.norm(c, axis=1))

    def get_filtered_sample(self, x, sample):
        """
        Filter the LoRs samples using the prior distribution and observations with the application of a Gaussian kernel.

        Parameters:
        x (array-like): The prior position based on the predicted distribution.
        sample (array-like): The LoR sample containing start and end points of each LoR.

        Returns:
        array-like: Filtered LoR sample after applying the Gaussian kernel filtering.
        """
        # print("x: ",x)
        # print("sample: ",sample)
        # Calculate distances between the prior position and each LoR in the sample
        dists = self.dist(x, sample)
        # print(dists)
        # Normalize distances
        dists = dists / np.linalg.norm(dists)
        # Get the times from the LoR sample
        t_kde = sample[:, 0]
        # Create a Gaussian kernel density estimator (KDE) using the normalized distances
        kde = gaussian_kde(dists)
        # Calculate density values using the KDE for each time point
        density_values = kde(t_kde)
        # Sort the distances and select the top 95% based on density values
        sorted_indices = np.argsort(density_values)[::-1]
        selected_indices = sorted_indices[:int(0.95 * len(dists))]
        # Get the filtered LoR sample based on selected indices
        filtered_sample = sample[selected_indices]

        return filtered_sample

    def get_observations(self, filtered_sample):
        """
        Generate observations using PEPT-ML from subsamples of the current sample.

        Parameters:
        filtered_sample (array-like): The filtered LoR sample obtained after applying the Gaussian kernel filtering.

        Returns:
        array-like: List of observations generated by PEPT-ML from subsamples.
        """
        max_tracers = 1
        observations = []
        # print(filtered_sample)
        # Generate observations from subsamples
        for i in range(20):
            # Create a subsample by randomly selecting a portion of the filtered sample
            subsample = random.sample(list(filtered_sample), int(0.8 * len(filtered_sample)))
            # Define a PEPT pipeline for subsample processing
            pipe_sub = pept.Pipeline([
                Cutpoints(max_distance=0.5),
                HDBSCAN(true_fraction=0.6, max_tracers=max_tracers),
                SplitLabels() + Centroids(error=False),
                Stack(),
            ])
            # Create a LineData object using the subsample
            subsample = pept.LineData(subsample)
            # Fit the PEPT pipeline to the subsample to generate an observation
            observation = pipe_sub.fit_sample(subsample)
            # Check if the observation is valid and append its first point to the observations list
            if observation.points.shape[0] > 0 and ~np.isnan(observation.points).any():
                observations.append(observation.points[0])
        return observations

    def get_posterior(self, x, start_idx):
        """
        Estimate posterior distribution given observations.

        Args:
            x (array): Prior mean position
            start_idx (int): Index of first sample

        """
        sample = self.lors[start_idx:start_idx + self.sample_size]
        # the current timestep
        t = np.mean(np.array(sample)[:, 0])
        # get the posterior distribution
        filtered_sample = self.get_filtered_sample(x, sample)
        observations = self.get_observations(filtered_sample)
        prior_mean = np.array(x)
        if len(observations ) != 0:
            observed_data = np.array(observations)[:, 1:]
            with pm.Model() as model:
                pos = pm.MvNormal('pos', mu=prior_mean, cov=self.prior_std, shape=3)
                likelihood = pm.Normal('likelihood', mu=pos, observed=observed_data, shape=observed_data.shape)

                trace = pm.sample(100, tune=1000, cores=1, progressbar=False,step=pm.Metropolis())
            posterior_samples = trace['pos']
            posterior_mean = np.mean(posterior_samples, axis=0)
            self.trajectories.append(np.c_[t, posterior_mean[0], posterior_mean[1], posterior_mean[2]][0])

    def get_trajectories(self):
        """
        Retrieves particle trajectories using the PEPT-Bayesian algorithm.

        Returns:
            PointData: reconstructed particle trajectories.
        """
        initial_positions = self.init_pos()
        # print("ini_pos: ", initial_positions)
        if self.sliding_window:
            start_idx = self.step_size * 3
            for i in tqdm(range((len(self.lors) - self.sample_size) // self.step_size)):
                if i >= 3:
                    sample = self.lors[start_idx:start_idx + self.sample_size]
                    t = np.mean(np.array(sample)[:, 0])
                    velocity1 = self.calculate_velocity(np.array(self.trajectories)[-3, 1:],
                                                        np.array(self.trajectories)[-2, 1:],
                                                        np.array(self.trajectories)[-3, 0],
                                                        np.array(self.trajectories)[-2, 0])
                    velocity2 = self.calculate_velocity(np.array(self.trajectories)[-2, 1:],
                                                        np.array(self.trajectories)[-1, 1:],
                                                        np.array(self.trajectories)[-2, 0],
                                                        np.array(self.trajectories)[-1, 0])
                    acceleration = self.calculate_acceleration(velocity1, velocity2, np.array(self.trajectories)[-2, 0],
                                                               np.array(self.trajectories)[-1, 0])
                    time_interval = 0.5 * (t - np.array(self.trajectories)[-2, 0])
                    x = self.predict_next_position(np.array(self.trajectories)[-1, 1:], velocity2, acceleration,
                                                   time_interval)
                    self.get_posterior(x, start_idx)
                    start_idx += self.step_size

        elif not self.sliding_window:
            start_idx = self.sample_size * 3
            for i in tqdm(range(len(self.lors) // self.sample_size)):
                if i >= 3:
                    sample = self.lors[start_idx:start_idx + self.sample_size]
                    t = np.mean(np.array(sample)[:, 0])
                    velocity1 = self.calculate_velocity(np.array(self.trajectories)[-3, 1:],
                                                        np.array(self.trajectories)[-2, 1:],
                                                        np.array(self.trajectories)[-3, 0],
                                                        np.array(self.trajectories)[-2, 0])
                    velocity2 = self.calculate_velocity(np.array(self.trajectories)[-2, 1:],
                                                        np.array(self.trajectories)[-1, 1:],
                                                        np.array(self.trajectories)[-2, 0],
                                                        np.array(self.trajectories)[-1, 0])
                    acceleration = self.calculate_acceleration(velocity1, velocity2, np.array(self.trajectories)[-2, 0],
                                                               np.array(self.trajectories)[-1, 0])
                    time_interval = 0.5 * (t - np.array(self.trajectories)[-2, 0])
                    x = self.predict_next_position(np.array(self.trajectories)[-1, 1:], velocity2, acceleration,
                                                   time_interval)
                    # print("predicted prior position: ",x)
                    self.get_posterior(x, start_idx)
                    start_idx += self.sample_size

        return pept.PointData(self.trajectories[3:])

    def clear_trajectories(self):
        """
        Clears the stored particle trajectories.
        """
        self.trajectories = []



