# Generating and Designing DNA with Deep Generative Models

A TensorFlow/Keras implementation of a **Wasserstein GAN with Gradient Penalty (WGAN-GP)** for generating synthetic DNA sequences, inspired by [Killoran et al. (2017)](https://arxiv.org/abs/1712.06148).

This repository contains the code, notebooks, and generated samples from an academic mini-project on deep generative modeling of DNA. The main experiment trains a GAN on human DNA sequences, generates novel 100-base-pair sequences, and compares their nucleotide statistics with real data. An additional notebook explores a CNN classifier on a public enhancer dataset.

> **Project status:** research/teaching prototype. The GAN training and sequence generation are implemented and were run successfully. The classifier and paper-style figure notebooks are exploratory and are not integrated into a predictor-guided design pipeline. See [Current limitations](#current-limitations).

---

## Table of contents

- [Overview](#overview)
- [Repository structure](#repository-structure)
- [Datasets](#datasets)
- [Model](#model)
- [Training](#training)
- [Results](#results)
- [Notebooks](#notebooks)
- [Setup](#setup)
- [Reproducing the main experiment](#reproducing-the-main-experiment)
- [Current limitations](#current-limitations)
- [References](#references)

---

## Overview

DNA can be represented as a sequence of four nucleotides: **A, C, G, T**. A generative model can learn the statistical structure of real genomic sequences and then sample new sequences that resemble the training distribution.

This project uses a **WGAN-GP** because standard GAN training can be unstable on discrete sequence data. The Wasserstein objective gives the discriminator a meaningful scalar score, and the gradient penalty enforces the Lipschitz constraint that WGANs require. DNA is encoded as a one-hot matrix of shape `(sequence_length, 4)`, and the generator outputs a probability distribution over the four nucleotides at every position.

The main goals are:

1. Learn the nucleotide composition and short-range patterns of human DNA sequences.
2. Generate novel, fixed-length DNA sequences from a 100-dimensional latent vector.
3. Compare generated sequences with real sequences using base composition, GC content, and k-mer statistics.
4. Explore a CNN classifier for a public enhancer dataset as a possible downstream component.

The original paper also describes **activation maximization** and a **joint GAN + predictor design method** for optimizing properties such as protein binding. Those design/optimization methods are **not implemented in this repository**; the code here covers the generative-model and classification parts.

---

## Repository structure

```text
.
├── DNA2.ipynb                  # Main WGAN-GP training, generation, and sequence-logo plots
├── DNA2_extension.ipynb        # CNN classifier on the human_enhancers_cohn dataset (experimental)
├── graph_0.ipynb               # Real-vs-generated sequence analysis (base/GC/k-mer plots)
├── graph_2.ipynb               # Paper-style figure emulation using synthetic data
├── Test_0.ipynb                # Scratch WGAN sanity check on random DNA
├── data/
│   ├── human.txt               # Human gene-family DNA sequences (used by DNA2.ipynb)
│   ├── chimpanzee.txt          # Chimpanzee gene-family sequences (not used by current notebooks)
│   ├── dog.txt                 # Dog gene-family sequences (not used by current notebooks)
│   └── example_dna.fa          # Small FASTA example
├── Dataset-Genomic-Benchmarks-Project-2023.png  # Dataset reference screenshot
├── generated_sequences_2.txt   # 1,000 generated 100-bp sequences from the trained generator
├── README.md
└── .gitignore
```

The following are **not tracked** by Git (see `.gitignore`):

- model binaries (`*.h5`)
- the large, unused `dna_sequence.csv`
- local notes and presentation files
- Jupyter checkpoints
- the third-party paper and internal report PDFs

`generator_model_2.h5` is created when `DNA2.ipynb` finishes training.

---

## Datasets

### Human gene-family dataset (`data/human.txt`)

The main notebook uses the Kaggle **Human DNA Sequence** dataset, which contains **4,380 variable-length protein-coding DNA sequences** labelled with seven gene families:

| Label | Gene family |
|---:|---|
| 0 | G protein-coupled receptors |
| 1 | Tyrosine kinase |
| 2 | Tyrosine phosphatase |
| 3 | Synthetase |
| 4 | Synthase |
| 5 | Ion channel |
| 6 | Transcription factor |

The sequences vary from a few bases to over 18,000 bases. Most begin with the start codon `ATG` and end with a stop codon (`TAA`, `TAG`, or `TGA`).

The current notebook **does not use the class labels**. It keeps the first 100 bases of each sequence and pads shorter sequences with `A`, so the GAN learns from 100-bp prefixes of coding sequences rather than full genes or regulatory regions.

`chimpanzee.txt` and `dog.txt` contain the same kind of gene-family data for other species, but they are not used by the current notebooks.

**Source:** [Kaggle — DNA Sequence Dataset](https://www.kaggle.com/datasets/nageshsingh/dna-sequence-dataset)

### Enhancer dataset (`human_enhancers_cohn`)

`DNA2_extension.ipynb` loads `human_enhancers_cohn` through the [Genomic Benchmarks](https://github.com/Genomic-Org/GenomicBenchmarks) library. It is a binary enhancer/non-enhancer classification dataset with:

- 20,843 training sequences
- 6,948 test sequences
- 500-bp sequences

This is an **enhancer classification** dataset, not a disease-label dataset. The extension notebook is experimental and is not connected to the generator.

### Unused 50-mer file (`dna_sequence.csv`)

`dna_sequence.csv` contains 672,652 soft-masked 50-bp genomic fragments. It is not referenced by any notebook and is excluded from Git because of its size (about 35 MB).

---

## Model

### Generator

The generator maps a 100-dimensional latent vector to a `100 × 4` nucleotide probability matrix:

```text
Input: (100,)
  → Dense(100 × 64 = 6400, ReLU)
  → Reshape(100, 64)
  → BatchNormalization
  → Conv1D(64 filters, kernel 7, padding="same", ReLU)
  → BatchNormalization
  → Conv1D(48 filters, kernel 3, padding="same", ReLU)
  → Conv1D(4 filters, kernel 1, padding="same", softmax)
Output: (100, 4)
```

At generation time, the output is decoded by taking the `argmax` over the four nucleotide channels at each position.

### Discriminator

The discriminator receives a one-hot sequence and returns a scalar score:

```text
Input: (100, 4)
  → Conv1D(48 filters, kernel 7, stride 2, padding="same")
  → LeakyReLU(0.2)
  → Conv1D(32 filters, kernel 3, stride 2, padding="same")
  → LeakyReLU(0.2)
  → Flatten
  → Dropout(0.2)
  → Dense(1)
Output: scalar
```

### WGAN-GP loss

The discriminator is trained to maximize the score of real data and minimize the score of generated data:

```text
L_D = mean(D(fake)) - mean(D(real)) + λ · gradient_penalty
L_G = -mean(D(fake))
```

The gradient penalty is computed on random interpolations between real and generated sequences.

---

## Training

The main experiment in `DNA2.ipynb` uses:

| Hyperparameter | Value |
|---|---:|
| Sequence length | 100 |
| Nucleotides | A, C, G, T |
| Latent dimension | 100 |
| Batch size | 16 |
| Epochs | 100 |
| Critic updates per generator update | 5 |
| Gradient penalty weight | 10.0 |
| Optimizer | Adam |
| Learning rate | 5e-5 |
| Adam β₁ | 0.0 |
| Adam β₂ | 0.9 |

Training logs from the executed notebook show the discriminator loss moving toward zero and the generator loss plateauing near `-8`, which is consistent with stable WGAN-GP training on this small dataset.

---

## Results

The main notebook successfully trained on **4,380 sequences** with input shape `(4380, 100, 4)`, saved the generator, and produced **1,000 novel 100-bp sequences**.

Basic comparison between the generated sequences and the first 100 bp of the real human sequences:

| Statistic | Real (first 100 bp) | Generated |
|---|---:|---:|
| Mean GC content | 0.555 | 0.557 |
| A frequency | 0.230 | 0.234 |
| C frequency | 0.269 | 0.270 |
| G frequency | 0.286 | 0.287 |
| T frequency | 0.214 | 0.210 |
| Sequences starting with `ATG` | 86.3% | 83.5% |
| Shared 6-mers | — | 4,089 of 4,090 generated 6-mers appear in the real set |

These numbers show that the generator learned the overall nucleotide composition and the strong start-codon bias of the training data. They do **not** establish that it learned higher-level biological grammar, motifs, or regulatory function.

A previous local run of the classifier on `human_enhancers_cohn` reached **69.69% test accuracy** after 10 epochs. The current `DNA2_extension.ipynb` does not run in this environment because the `genomic_benchmarks` package is missing.

### Important note about the figures

`graph_2.ipynb` reproduces the visual style of figures from the paper (edit distance, oracle binding scores, Mad/Max/E2f4 binding) but generates those plots from **random synthetic distributions**, not from the trained model or real binding experiments. They are illustrative only and should not be interpreted as experimental results.

`graph_0.ipynb` uses the real `human.txt` data and the generated sequences for its comparison plots, but some cells still contain outdated file paths. See [Reproducing the main experiment](#reproducing-the-main-experiment).

---

## Notebooks

### `DNA2.ipynb` — main experiment

End-to-end WGAN-GP training and sampling:

1. Load and clean `human.txt`.
2. One-hot encode sequences to `(100, 4)`.
3. Build the generator and discriminator.
4. Train with WGAN-GP for 100 epochs.
5. Save `generator_model_2.h5`.
6. Load the generator and sample 1,000 sequences.
7. Plot real and generated nucleotide frequencies and sequence logos.
8. Save generated sequences to a text file.

The notebook currently uses a Google Colab path:

```python
FILENAME = '/content/drive/MyDrive/human.txt'
```

Change it to `data/human.txt` when running locally.

### `DNA2_extension.ipynb` — CNN classifier

Loads `human_enhancers_cohn`, one-hot encodes 500-bp sequences, and trains a small CNN classifier. This notebook is exploratory and currently requires the `genomic-benchmarks` package.

A previous local run reached 69.69% test accuracy.

### `graph_0.ipynb` — real vs generated analysis

Computes and plots:

- 6-mer frequency correlation between real and generated sequences
- nucleotide distribution
- position-wise base probabilities
- GC-content distributions

Some cells reference `human.txt` and `generated_dna_sequences.txt` instead of `data/human.txt` and `generated_sequences_2.txt`; update those paths before rerunning.

### `graph_2.ipynb` — paper-style figures

Generates synthetic distributions that mimic the look of figures from Killoran et al. This notebook is useful for layout/visualization experiments but **does not contain model measurements**.

### `Test_0.ipynb` — scratch experiment

A small WGAN trained on uniformly random DNA. It is a sanity check for the training loop, not a scientific experiment. The final cell calls `plot_losses` and `plot_dna_sequences`, which are not defined in the notebook.

---

## Setup

Python 3.10 or 3.11 is recommended (the notebooks were run with TensorFlow/Keras and Python 3.10/3.11).

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the core dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow logomaker jupyter
```

For the enhancer classifier notebook, also install:

```bash
pip install genomic-benchmarks
```

---

## Reproducing the main experiment

1. Clone the repository.
2. Make sure `data/human.txt` exists.
3. Open `DNA2.ipynb`.
4. Change the input path:

   ```python
   FILENAME = 'data/human.txt'
   ```

5. Run all cells. The notebook will train the GAN, save the generator, and write generated sequences.
6. To regenerate the comparison plots, open `graph_0.ipynb` and update the paths to:

   ```python
   human_seqs = load_sequences('data/human.txt')
   gen_seqs = load_sequences('generated_sequences_2.txt')
   ```

Training on CPU is possible but slow; a GPU environment is recommended.

---

## Current limitations

- The main GAN is trained on **100-bp prefixes of coding gene-family sequences**, not on the chromosome-1 or enhancer data used in the original paper.
- The gene-family labels are ignored during GAN training.
- The classifier is a separate **enhancer/non-enhancer** model. It is not a disease predictor and is not connected to the generator.
- Predictor-guided generation, activation maximization, joint GAN + predictor optimization, splice-site modeling, and multi-objective design are **not implemented** here.
- `graph_2.ipynb` contains **synthetic/illustrative figures**, not experimental binding or edit-distance results.
- There is no quantitative generative evaluation such as held-out likelihood, Fréchet-style distance, or distributional comparison against a baseline.
- No wet-lab validation was performed. Generated sequences are computational candidates only.
- The report and presentation describe a broader intended system; this README documents the subset that is actually implemented in the notebooks.

---

## References

1. Killoran, N., Lee, L. J., Delong, A., Duvenaud, D., & Frey, B. J. (2017).  
   *Generating and designing DNA with deep generative models.*  
   arXiv:1712.06148. <https://arxiv.org/abs/1712.06148>

2. Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V., & Courville, A. (2017).  
   *Improved Training of Wasserstein GANs.* NeurIPS.

3. Genomic Benchmarks.  
   <https://github.com/Genomic-Org/GenomicBenchmarks>

4. Kaggle DNA Sequence Dataset.  
   <https://www.kaggle.com/datasets/nageshsingh/dna-sequence-dataset>

---

## Citation

If you use this code or build on it, please cite the original paper:

```bibtex
@article{killoran2017generating,
  title   = {Generating and designing DNA with deep generative models},
  author  = {Killoran, Nathan and Lee, Leo J. and Delong, Andrew and Duvenaud, David and Frey, Brendan J.},
  journal = {arXiv preprint arXiv:1712.06148},
  year    = {2017}
}
```
