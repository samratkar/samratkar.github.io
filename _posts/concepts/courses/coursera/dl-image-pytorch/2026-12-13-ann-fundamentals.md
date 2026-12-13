---
layout: mermaid
tags : [coursera, DL, Image-classification]
title : "ANN fundamentals"
category : Fundamentals
subcategory : Artificial Neural Network
textbook : []
deliveries : []
---

1. Tasks of computer vision - image classification. 2012 - ImageNet - 1st ANN for image classification - 16% error.
2. New use cases with GenAi - generating images from input text, generating novel custom images from input images and texts, leveraging content from multiple input modalities (image, text and audio) to generate new content.
3. Generating video from text / images.
4. Traditional ML 
![](/assets/coursera/image-classification-pytorch/trad-ml.png)
     - SME identifies the features to be extracted from the images. 
     - pass the features to classification algorithm. 
     - basically the subject matter expert needs to now all the features that needs to be extracted and then know all the rules based on which the classification needs to be done. 
5. In ANN feature extraction and classification can be done in one step. both these subtass require just labeled data. 
6. in traditional classifier like that of SVM and others, you need to extract features first. in the case of ANN the features are automatically identified and classification done in one step. humans don't need to come up with rules to classify, as is being done in traditional ml. 
![](/assets/coursera/image-classification-pytorch/ANN-highlevel.png)
7. Activation functions

   | Activation Function | Formula | Graph | Output Range | PyTorch | Usage |
   | :--- | :--- | :---: | :--- | :--- | :--- |
   | **Linear (Identity)** | `f(x) = x` | ![Linear](/assets/coursera/image-classification-pytorch/activation-linear.svg) | `(-∞, +∞)` | `nn.Identity()` | Output layer for **regression** tasks (predicting unbounded continuous values). Not used in hidden layers since stacking linear layers collapses to a single linear transformation. |
   | **Sigmoid** | `σ(x) = 1 / (1 + e⁻ˣ)` | ![Sigmoid](/assets/coursera/image-classification-pytorch/activation-sigmoid.svg) | `(0, 1)` | `nn.Sigmoid()` | Output layer for **binary classification** (or multi-label classification) to produce probabilities; also used in LSTM/GRU gates. Avoided in deep hidden layers due to vanishing gradients and non-zero-centered outputs. |
   | **Tanh** | `f(x) = (eˣ - e⁻ˣ) / (eˣ + e⁻ˣ)` | ![Tanh](/assets/coursera/image-classification-pytorch/activation-tanh.svg) | `(-1, 1)` | `nn.Tanh()` | Hidden layers in shallow networks and RNNs/LSTMs (zero-centered outputs aid optimization), and **image generation** outputs scaled to `[-1, 1]` (e.g., GANs). Still saturates for large inputs. |
   | **ReLU** | `f(x) = max(0, x)` | ![ReLU](/assets/coursera/image-classification-pytorch/activation-relu.svg) | `[0, +∞)` | `nn.ReLU()` | **Default hidden-layer activation** for ANNs and CNNs in image classification. Fast to compute and avoids vanishing gradients for `x > 0`, though inactive neurons can suffer from "dying ReLU". |
   | **Leaky ReLU** | `f(x) = max(αx, x)` | ![Leaky ReLU](/assets/coursera/image-classification-pytorch/activation-leaky-relu.svg) | `(-∞, +∞)` | `nn.LeakyReLU(0.01)` | Hidden layers in **GANs and deep CNNs** to prevent "dying ReLU" by allowing a small non-zero gradient (`α`, typically `0.01`) when `x < 0`. |
   | **ELU** | `x` if `x > 0`, else `α(eˣ - 1)` | ![ELU](/assets/coursera/image-classification-pytorch/activation-elu.svg) | `(-α, +∞)` | `nn.ELU()` | Hidden layers where smooth negative saturation and near-zero mean activations help convergence over ReLU, at slightly higher compute cost (`exp`). |
   | **GELU** | `f(x) = x · Φ(x)` | ![GELU](/assets/coursera/image-classification-pytorch/activation-gelu.svg) | `≈ (-0.17, +∞)` | `nn.GELU()` | Standard hidden activation in **Transformers, Vision Transformers (ViT)**, and modern architectures; smoothly weights inputs by their Gaussian CDF. |
   | **SiLU (Swish)** | `f(x) = x · σ(x)` | ![SiLU](/assets/coursera/image-classification-pytorch/activation-silu.svg) | `≈ (-0.28, +∞)` | `nn.SiLU()` | Hidden layers in modern CNNs (e.g., **EfficientNet**, YOLO) and diffusion models; smooth and non-monotonic, often outperforming ReLU in very deep networks. |
   | **Softmax** | `e^(zᵢ) / Σⱼ e^(zⱼ)` | ![Softmax](/assets/coursera/image-classification-pytorch/activation-softmax.svg) | `(0, 1)`, `Σ = 1` | `nn.Softmax(dim=-1)` | Output layer for **multi-class classification** (e.g., ImageNet 1000 classes) to convert raw logits into a probability distribution. Note: `nn.CrossEntropyLoss()` applies `LogSoftmax` internally during training. |

