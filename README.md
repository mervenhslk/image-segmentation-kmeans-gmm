# Image Segmentation: K-Means vs. GMM (From Scratch)

A from-scratch Python implementation of **K-Means Clustering** and **Gaussian Mixture Models (GMM)** using only **NumPy** for color-based image segmentation and visual comparison across multiple cluster counts ($K = 2, 3, 4, 5$).

## Key Features
- **Custom K-Means Implementation:** Random centroid initialization, Euclidean distance assignment, iterative centroid updates, and convergence detection.
- **Custom GMM (EM Algorithm) Implementation:**
  - Multivariate Gaussian PDF computation with covariance regularization ($\epsilon = 10^{-6}$) to prevent singular matrix errors.
  - Full Expectation-Maximization (E-Step & M-Step) loop with soft probability assignments.
- **Automated Benchmarking Pipeline:** Processes all images in the `images/` directory, runs both algorithms for $K \in \{2, 3, 4, 5\}$, and saves side-by-side comparisons (Original | K-Means | GMM) to `results/`.

## Tech Stack
- **Python 3**
- **NumPy** (Vectorized matrix operations, linear algebra)
- **Matplotlib** (Image I/O and visualization)

## Project Structure
```text
├── images/                 # Input images (.jpg / .png)
├── results/                # Generated side-by-side segmentation outputs
├── assignment3.py          # Core K-Means, GMM, and automation script
├── requirements.txt        # Project dependencies
└── README.md
```

## How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/mervenhslk/image-segmentation-kmeans-gmm.git
   cd image-segmentation-kmeans-gmm
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Place your input images (`.jpg` or `.png`) into the `images/` folder and run:
   ```bash
   python assignment3.py
   ```
   All comparison plots will be saved automatically in the `results/` folder.
