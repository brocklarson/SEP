# Setup  

All of the dependencies are listed in the requirements.txt. To install all dependencies, run  

```bash
pip install -r requirements.txt
```

## How To Use Notebook  
 
There are 10 input channels in the `dataset/` folder. These represent the raw per-channel OMNI/GOES time series data in gzipped CSVs and are the inputs for the preprocessing step.  

Run the notebook in the following order since subsequent notebooks depend on the output of previous notebooks.  

1. **`preprocessing.ipynb`** — builds the multivariate time series dataset from the raw per-channel CSVs in `dataset/`, and produces the chronological 70/10/20 train/validation/test split used by every downstream experiment.  
2. **`baseline.ipynb`** - runs various classifiers against the dataset and reports metrics on test set to compare results against final model.  
3. **`triplet_loss.ipynb`** - applies triplet loss with multiple encoders (CNN, RNN, GRU, LSTM), and then combines varous classifiers with each encoder while performing a Sobol-based search pattern on hyperparameters.  
3. **`lime.ipynb`** - (Optional) applies a Local Interpretable Model-agnostic Explanation (LIME) system on the triplet loss model established in the previous notebook for the purpose of seeing what the triplet loss model is using to make its predictions. This is not a part of the report and was built purely out of interest and curiosity.    


# Pipeline Overview  
1. Compile 10 raw per-feature CSVs into a usable tensor  
    * Read the last 288 columns from each csv and check for NaN or inf values  
    * Convert labels into a binary classification of SEP and NSEP  
    * Stack in resulting X tensor of shape (N, 288, 10) and a y tensor of shape (N,) 

2. Split dataset chronologically (70/10/20) while maintaining class imbalance across sets  

3. Normalize dataset per feature (Two separate approaches in codebase until I settle on one over the other)  
    * Hybrid normalization where the applied normalization is based on the statistical behavior of the channel  
        * $F$ : Log + Z-score  
        * $N_p$ : Log + Z-score  
        * $P_4$ : Log + Z-score
        * $P_5$ : Log + Z-score
        * $P_6$ : Log + Z-score
        * $T_p$ : Log + Z-score
        * $V$ : Z-score
        * $V_x$ : Z-score
        * $Xl$ : Log + Z-score
        * $Xs$ : Log + Z-score

4. Test baseline classifiers  

5. Implement triplet loss  
    * Configuration   
        * Triplet loss using Euclidean distance  
        * Three encoder options to compare  
            * 1-D Convolutional Encoder  
            * GRU Encoder  
            * LSTM Encoder
            * MLP Encoder using catch22 extracted features
        * Anchor selection using hard and semi-hard NSEPs  
            * Refresh hard negative pool every 250 steps as embedding space changes  
        * Tune and evaluate various downstream classifiers  
            * Logistic Regression  
            * Centroid  
            * kNN  
            * SVM  
            * XGBoost  
    * Primary Challenge  
        * Overfitting  
        * How much is contrastive learning adding? 
    * Experiments  
        * Run each classifier without training to ensure triplet loss is adding value  
        * Sobol-based search grid tuning   
            * learning rate: 10 ** rng.uniform(-5, -3)  
            * weight decay: 10 ** rng.uniform(-2.5, -1.0)  
            * margin: rng.uniform(0.2, 0.6)  
            * dropout: rng.choice([0.2, 0.3, 0.4, 0.5])  
            * hidden channels: rng.choice([32, 64, 128])  
            * embedding dimensions: rng.choice([16, 32])  
            * hard anchor fraction: rng.uniform(0.0, 0.8)  
            * hard negatives pool: 10 ** rng.uniform(2.0, 3.5)  
            * include hard negatives: rng.choice([True, False])  
        * Classifier specific tuning  
            * kNN    
                * k: rng.choice([5, 10, 20, 40, 80])  
            * SVM  
                * kernel: rng.choice(["linear", "rbf"])  
                * C: 10 ** rng.uniform(-2, 1)  
                * gamma: 10 ** rng.uniform(-3, -1)  
            * XGBoost  
                * max depth: rng.choice([2, 3, 4, 6])  
                * min child weight: rng.choice([1, 5, 10, 20])  
                * n esclatimators: rng.choice([100, 200, 400])  
                * learning rate: 10 ** rng.uniform(-2, -0.7)  
                * colsample bytree: rng.choice([0.3, 0.5, 0.8, 1.0])  
        * Epochs = (steps × batch size) / training set size => (256 * 1000) / 12,455 ≈ 20.6 epochs
            * Approximate because training is done for an amount of gradient steps

6. (Optional) Apply LIME model to see model prediction explanations  


# Baseline Classification Results  

* Logistic Regression 
    * Tune the C, class_weight, and threshold parameters on validation set, then test on test set
    * TSS: 0.4297 ± 0.0000  
* XGBoost  
    * Tune the learn_rate, scale_pos_weight, max_depth, min_child_weight, and colsample_bytree, then test on test set
    * TSS: 0.6545 ± 0.0080  
* GRU
    * Tune the units, dropout, layers, learning rate, and batch size, then test on test set
    * TSS: 0.5951 ± 0.0323  
* SVM
    * Extract catch22 features and tune the class weight, gamma, and kernel, then test on test set
    * TSS: 0.4876 ± 0.0000 
* MLP
    * Tune the dropout, weight decay, learning rate, and batch size, then test on test set
    * TSS: 0.5195 ± 0.0134 
* LSTM
    * Tune the dropout, layers, learning rate, and batch size, then test on test set
    * TSS: 0.6266 ± 0.0151 
* RNN
    * Tune the dropout, layers, learning rate, and batch size, then test on test set
    * TSS: 0.6130 ± 0.0318 
* CNN
    * Tune the kernel, dropout, layers, learning rate, and batch size, then test on test set
    * TSS: 0.4227 ± 0.0751 

# Triplet Loss Results 

5. Implement Triplet Loss  
    * Logistic Regression  
        * TSS: 0.667 ± 0.021      
    * Centroid  
        * TSS: 0.637 ± 0.026  
    * kNN  
        * TSS: 0.637 ± 0.025  
    * SVM  
        * TSS: 0.624 ± 0.013   
    * XGBoost  
        * TSS: 0.619 ± 0.046 




Misc Things I tried that didn't result in improvement
* Standard loss  
* Anchored triplet loss (All other anchors of same class used as positives)  
* Selective detach (Negatives pushed away but positives aren't pull together)  
* Semi-hard negatives
* Distance-weighted negatives  
* Refresh triplet pool every so often as the change in embedding space  
* Exclude examples close in time  
* Amount of anchors  
* Amount of negatives per anchor  
* Learning rate, margin, weight decay, dropout  
* Early stopping  
* Feature selection  
* Multiple encoders  
* Multiple classifiers  
* Sobol sampler approach to random search  
* Increasing historical memory