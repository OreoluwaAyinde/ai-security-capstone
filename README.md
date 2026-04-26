\# AI Security Capstone



\## Overview

This project demonstrates how machine learning systems can be attacked and defended using adversarial machine learning techniques. A convolutional neural network (CNN) was trained on the MNIST handwritten digit dataset using PyTorch.



The project then applied a Fast Gradient Sign Method (FGSM) adversarial attack to intentionally fool the model. After that, a defense method using adversarial training was implemented to improve robustness.



\---



\## Tools Used

\- Python 3.12

\- PyTorch

\- Torchvision

\- NumPy

\- Matplotlib



\---



\## Project Components



\### 1. Baseline Model

A CNN model was trained on the MNIST dataset to classify handwritten digits.



\### 2. Adversarial Attack

FGSM was used to add small perturbations to images, causing a major drop in model accuracy.



\### 3. Defense Technique

Adversarial training was used to retrain the model on adversarial examples and improve resistance to attacks.



\---



\## Results



| Stage | Accuracy |

|------|----------|

| Clean Model | 98% |

| Under FGSM Attack | 5% |

| After Defense | 89% |



\---



\## Files Included



\- `main.py` – Full training, attack, defense, and graph generation script

\- `results.png` – Accuracy comparison graph

\- `README.md` – Project documentation



\---



\## How to Run



```bash

pip install torch torchvision matplotlib numpy

python main.py

