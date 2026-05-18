# Non-Linear System Identification via Hybrid Genetic Algorithms

A custom Hybrid Genetic Algorithm (GA) developed to find the analytical expression (System Identification / Function Approximation) of an unknown, non-linear black-box system with two inputs. This project was developed as part of the Optimization Techniques course at the Aristotle University of Thessaloniki (AUTH).

## ✨ Features
- **Custom Genetic Operators:** Built from scratch in MATLAB, featuring Tournament Selection, Arithmetic Crossover, and Adaptive Mutation to maintain population diversity and avoid local minima.
- **High-Dimensional Optimization:** The mathematical model is structured as a linear combination of 15 Gaussian functions. The algorithm simultaneously tunes **75 continuous parameters** (15 weights, 30 centers, and 30 widths).
- **Overfitting Prevention:** Incorporates strict evaluation mechanisms comparing Training MSE and Validation MSE.
- **High Precision:** Achieves an excellent generalization capability with a Mean Squared Error (MSE) in the order of `1e-4`, successfully learning the complex system topography without overfitting.

## 🛠️ Technologies & Concepts
- **Environment:** MATLAB
- **Domain:** Machine Learning, Function Approximation, Evolutionary Computation
- **Algorithms:** Constrained & Unconstrained Hybrid Genetic Algorithms

## 📊 Methodology Overview
Unlike classical gradient-based methods which might get trapped in local minima in highly non-convex landscapes, this approach utilizes a population-based evolutionary strategy. The objective function minimizes the error between the true system output and the Gaussian network approximation. The adaptive mutation rate ensures that as the population converges toward the global optimum, the search space narrows down for fine-tuning the 75 parameters.
