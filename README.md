# IRP

This project is the Individual Research Project(IRP) of Binyi Zou(CID: 02256011) for MSc Environmental Data Science and Machine Learning at Imperial College London, Department of Earth Science and Engineering. The title of this project is "PEPT-Bayesian: A New Method for Positron Emission Particle Tracking Based on Bayesian Inference". It is supervised by: Dr. Pablo Brito Parada, Prof. Jonathan Shock, Dr. Katie Cole and Mr. Rayhann Perin.


## Contents
- [Project Introduction](#project-introduction)
- [Installation](#installation)
- [File Directory](#file-directory)
- [License](#license)

## Project Introduction

PEPT, pioneered by the University of Birmingham, provides a non-invasive method for the 3D tracking of 'tracer' particles in a variety of systems such as particles, fluids or multiphase systems. It enables precise tracking of particle or fluid motion with very high accuracy and time resolution. Using penetrating gamma rays, PEPT can explore the internal dynamics of large, dense and optically opaque systems for industrial and scientific applications. PEPT includes labelling of particles with positron emitting radioisotopes. By detecting gamma rays from electron-positron annihilation, the technique can infer the spatial location of the tracer. Each detected gamma ray represents a line of response (LoR).

This project proposes a novel PEPT method: PEPT-Bayesian that is based on Bayesian Inference. The experiment has shown that PEPT-Bayesian can track the tracer sensitively and accurately even when the activity is low.

## Installation

Please follow these steps to set up the project within a Conda virtual environment:
1. Clone the repository to your local machine:
```
git clone https://github.com/ese-msc-2022/irp-bz722.git
```
2. Navigate to the project directory:
```
cd irp-bz722
```
3. Create a Conda virtual environment:
For Mac M1 chip:
```
conda create -c conda-forge -n irp python=3.9 pymc3
```
For Mac Intel chip:
```
conda create -c conda-forge -n irp python=3.9 pymc3 theano-pymc mkl mkl-service
conda activate irp
```
For Windows and Linux:
```
conda create -n irp python=3.9
```
4. Activate the Conda virtual environment:
```
conda activate irp
```
5. Install the required libraries and dependencies:
```
pip install -r requirements.txt
```
This project was run on Mac M1 chip. Due to the compatibility of the PyMC3 library, there may be some environment issues on other systems. If there are any problems when importing the packages, please contact the author.

## File Directory
```
.
├── README.md
├── environment.yml
├── info
│   ├── README.md
│   └── info.json
├── project
│   ├── Dataset
│   │   ├── LowActData
│   │   │   ├── NPY
│   │   │   │   ├── Ga68_1000uCi_NRW100_Size_300um_RW_TS_0.5ms_SS_0.5mm.npy
│   │   │   │   ├── Ga68_15uCi_NRW100_Size_300um_RW_TS_0.5ms_SS_0.5mm.npy
│   │   │   │   └── README.txt
│   │   │   └── Placements
│   │   │       ├── README.txt
│   │   │       └── RW_TS_0.5ms_SS_0.5mm.placements
│   │   ├── SingleParticle_NRW-100_500uCi_Circular.csv
│   │   └── SingleParticle_NRW-100_500uCi_Linear.csv
│   ├── Notebook
│   │   ├── 500uCi_300um.ipynb
│   │   └── turbulentFlow_300um.ipynb
│   └── source     
│       ├── evaluate.py
│       ├── pept_bayesian.py
│       ├── pept_ml.py
│       └── trajectories
│           ├── locs_ba_1000.pickle
│           ├── locs_ba_15.pickle
│           ├── locs_ba_sigma_0.1.pickle
│           ├── locs_ba_sigma_0.5.pickle
│           ├── locs_ba_sigma_1.0.pickle
│           ├── locs_ba_sigma_10.0.pickle
│           ├── locs_ba_sigma_2.0.pickle
│           ├── locs_ba_sigma_20.0.pickle
│           ├── locs_ba_sigma_3.0.pickle
│           ├── locs_ba_sigma_5.0.pickle
│           ├── locs_ba_size_test_100.pickle
│           ├── locs_ba_size_test_150.pickle
│           ├── locs_ba_size_test_200.pickle
│           ├── locs_ba_size_test_30.pickle
│           ├── locs_ba_size_test_50.pickle
│           ├── locs_ba_size_test_80.pickle
│           └── locs_ml_1000.pickle
├── LICENSE.md
├── reports
│   ├── README.md
│   ├── bz722-final-report.pdf
│   └── bz722-project-plan.pdf
└── requirements.txt

```

## License

This project is licensed under the MIT License - see the [LICENSE.md](LICENSE.md) file for details.
