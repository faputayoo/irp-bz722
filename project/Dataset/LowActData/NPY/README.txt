README

The data is stored in the *.npy format which is a fast and small binary format.  To load the data use np.load(*Path_to_file*) where np is numpy.  

The data is stored as (x1, y1, z1, x2, y2, z2, t1, t2).  The t2 is the second interaction time but can be ignored when not doing TOF PEPT.  
