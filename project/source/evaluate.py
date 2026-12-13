"""
evaluate.py
----------------------
Author: Binyi Zou
Last Modified: 2023-08-19

This class is aimed to evaluate the accuracy of estimated positions against true positions using interpolations.
"""

# packages
import numpy as np
from scipy.interpolate import interp1d
from sklearn.metrics import mean_squared_error

class Evaluate(object):
    """
       This class is aimed to evaluate the accuracy of estimated positions against true positions using interpolations.

       Attributes:
           locs_bir (array-like): Estimated positions from Bayesian Inference Reconstruction (BIR).
           locs_ml (array-like): Estimated positions from Machine Learning (ML) algorithm.
           locs_ba (array-like): Estimated positions from Bayesian Optimization (BA).
           locs_true (array-like): True positions for comparison.

       """
    def __init__(self,locs_bir=None,locs_ml=None,locs_ba=None,locs_true=None):
        """
        Initialize the Evaluate class.

        Parameters:
            locs_bir (array-like): Estimated positions from Bayesian Inference Reconstruction (BIR).
            locs_ml (array-like): Estimated positions from Machine Learning (ML) algorithm.
            locs_ba (array-like): Estimated positions from Bayesian Optimization (BA).
            locs_true (array-like): True positions for comparison.
        """
        self.locs_bir=locs_bir
        self.locs_ml=locs_ml
        self.locs_ba=locs_ba
        self.locs_true=locs_true


    def interpolate(self):
        """
        Interpolates estimated positions to match the time points of true positions.
        Calculates errors and RMSE between estimated and true positions.

        Returns:
            tuple: Tuple containing errors, RMSE and values of each axis for BIR, ML, and BA estimated positions.
        """
        t=self.locs_true.points[:,0]
        if self.locs_bir!=None:
            # get the times and coordinates of the fitted positions
            t_bir, x_bir, y_bir, z_bir = self.locs_bir.points[:,0], self.locs_bir.points[:, 1],self.locs_bir.points[:, 2], self.locs_bir.points[:, 3]
            t_ml, x_ml, y_ml, z_ml = self.locs_ml.points[:,0], self.locs_ml.points[:, 1],self.locs_ml.points[:, 2], self.locs_ml.points[:, 3]
            t_ba, x_ba, y_ba, z_ba = self.locs_ba.points[:, 0], self.locs_ba.points[:,1], self.locs_ba.points[:,2], self.locs_ba.points[:, 3]
            t_true, x_true, y_true, z_true = self.locs_true.points[:, 0], self.locs_true.points[:, 1], self.locs_true.points[:,2], self.locs_true.points[:, 3]

            # interpolate with in the intersection of the times
            t_min = max(t_bir[0], t_ml[0], t_ba[0])
            t_max = min(t_bir[-1], t_ml[-1], t_ba[-1])
            t = t[t >= t_min]
            t = t[t <= t_max]

            # get the interpolated data
            interp_x_bir = interp1d(t_bir, x_bir, kind='linear', fill_value='extrapolate')
            interp_y_bir= interp1d(t_bir, y_bir, kind='linear', fill_value='extrapolate')
            interp_z_bir = interp1d(t_bir, z_bir, kind='linear', fill_value='extrapolate')

            interp_x_ml = interp1d(t_ml, x_ml, kind='linear', fill_value='extrapolate')
            interp_y_ml = interp1d(t_ml, y_ml, kind='linear', fill_value='extrapolate')
            interp_z_ml = interp1d(t_ml, z_ml, kind='linear', fill_value='extrapolate')

            interp_x_ba = interp1d(t_ba, x_ba, kind='linear', fill_value='extrapolate')
            interp_y_ba = interp1d(t_ba, y_ba, kind='linear', fill_value='extrapolate')
            interp_z_ba = interp1d(t_ba, z_ba, kind='linear', fill_value='extrapolate')

            interp_x_true = interp1d(t_true, x_true, kind='linear', fill_value='extrapolate')
            interp_y_true = interp1d(t_true, y_true, kind='linear', fill_value='extrapolate')
            interp_z_true = interp1d(t_true, z_true, kind='linear', fill_value='extrapolate')

            x_error_bir=self.mean_abs_error(interp_x_bir(t),interp_x_true(t))
            y_error_bir = self.mean_abs_error(interp_y_bir(t), interp_y_true(t))
            z_error_bir = self.mean_abs_error(interp_z_bir(t), interp_z_true(t))
            rmse_bir=self.calculate_rmse(np.c_[interp_x_bir(t),interp_y_bir(t),interp_z_bir(t)],
                                         np.c_[interp_x_true(t),interp_y_true(t),interp_z_true(t)])

            x_error_ml = self.mean_abs_error(interp_x_ml(t), interp_x_true(t))
            y_error_ml = self.mean_abs_error(interp_y_ml(t), interp_y_true(t))
            z_error_ml = self.mean_abs_error(interp_z_ml(t), interp_z_true(t))
            rmse_ml = self.calculate_rmse(np.c_[interp_x_ml(t), interp_y_ml(t), interp_z_ml(t)],
                                           np.c_[interp_x_true(t), interp_y_true(t), interp_z_true(t)])

            x_error_ba = self.mean_abs_error(interp_x_ba(t), interp_x_true(t))
            y_error_ba = self.mean_abs_error(interp_y_ba(t), interp_y_true(t))
            z_error_ba = self.mean_abs_error(interp_z_ba(t), interp_z_true(t))
            rmse_ba = self.calculate_rmse(np.c_[interp_x_ba(t), interp_y_ba(t), interp_z_ba(t)],
                                           np.c_[interp_x_true(t), interp_y_true(t), interp_z_true(t)])


            return [x_error_bir,y_error_bir,z_error_bir,rmse_bir],[x_error_ml,y_error_ml,z_error_ml,rmse_ml],[x_error_ba,y_error_ba,z_error_ba,rmse_ba]

        else:
            # get the times and coordinates of the fitted positions

            t_ml, x_ml, y_ml, z_ml = self.locs_ml.points[:, 0], self.locs_ml.points[:, 1], self.locs_ml.points[:,
                                                                                           2], self.locs_ml.points[:, 3]
            t_ba, x_ba, y_ba, z_ba = self.locs_ba.points[:, 0], self.locs_ba.points[:, 1], self.locs_ba.points[:,
                                                                                           2], self.locs_ba.points[:, 3]
            t_true, x_true, y_true, z_true = self.locs_true.points[:, 0], self.locs_true.points[:,
                                                                          1], self.locs_true.points[:,
                                                                              2], self.locs_true.points[:, 3]

            # interpolate with in the intersection of the times
            t_min = max( t_ml[0], t_ba[0])
            t_max = min( t_ml[-1], t_ba[-1])
            t = t[t >= t_min]
            t = t[t <= t_max]

            # get the interpolated data
            interp_x_ml = interp1d(t_ml, x_ml, kind='linear', fill_value='extrapolate')
            interp_y_ml = interp1d(t_ml, y_ml, kind='linear', fill_value='extrapolate')
            interp_z_ml = interp1d(t_ml, z_ml, kind='linear', fill_value='extrapolate')

            interp_x_ba = interp1d(t_ba, x_ba, kind='linear', fill_value='extrapolate')
            interp_y_ba = interp1d(t_ba, y_ba, kind='linear', fill_value='extrapolate')
            interp_z_ba = interp1d(t_ba, z_ba, kind='linear', fill_value='extrapolate')

            interp_x_true = interp1d(t_true, x_true, kind='linear', fill_value='extrapolate')
            interp_y_true = interp1d(t_true, y_true, kind='linear', fill_value='extrapolate')
            interp_z_true = interp1d(t_true, z_true, kind='linear', fill_value='extrapolate')

            x_error_ml = self.mean_abs_error(interp_x_ml(t), interp_x_true(t))
            y_error_ml = self.mean_abs_error(interp_y_ml(t), interp_y_true(t))
            z_error_ml = self.mean_abs_error(interp_z_ml(t), interp_z_true(t))
            rmse_ml = self.calculate_rmse(np.c_[interp_x_ml(t), interp_y_ml(t), interp_z_ml(t)],
                                          np.c_[interp_x_true(t), interp_y_true(t), interp_z_true(t)])


            x_error_ba = self.mean_abs_error(interp_x_ba(t), interp_x_true(t))
            y_error_ba = self.mean_abs_error(interp_y_ba(t), interp_y_true(t))
            z_error_ba = self.mean_abs_error(interp_z_ba(t), interp_z_true(t))
            rmse_ba = self.calculate_rmse(np.c_[interp_x_ba(t), interp_y_ba(t), interp_z_ba(t)],
                                          np.c_[interp_x_true(t), interp_y_true(t), interp_z_true(t)])

            return [[x_error_ml, y_error_ml, z_error_ml, rmse_ml], [x_error_ba, y_error_ba, z_error_ba, rmse_ba]],[[interp_x_ml(t),interp_y_ml(t),interp_z_ml(t)],[interp_x_ba(t),interp_y_ba(t),interp_z_ba(t)],[interp_x_true(t),interp_y_true(t),interp_z_true(t)]],t


    def mean_abs_error(self,values,truth):
        """
        Computes the mean absolute error between the provided values and truth.

        Parameters:
            values (array-like): Estimated positions for comparison.
            truth (array-like): True positions for comparison.

        Returns:
            float: Mean absolute error between values and truth.
        """
        error=np.mean(np.absolute(values-truth))
        return error

    def calculate_rmse(self,values,truth):
        """
        Calculates the Root Mean Squared Error (RMSE) between the provided values and truth.

        Parameters:
            values (array-like): Estimated positions for comparison.
            truth (array-like): True positions for comparison.

        Returns:
            float: Root Mean Squared Error (RMSE) between values and truth.
        """

        rmse=mean_squared_error(truth,values,squared=False)

        return rmse


