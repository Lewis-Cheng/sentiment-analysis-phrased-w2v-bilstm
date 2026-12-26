#!/bin/bash
exec > >(tee -a pipeline.log) 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate intri_extri
# 1. Train the Word2Vec model with phrasing (skip if already done)
echo "Training phrased Word2Vec model..."
python train_phrased_w2v.py

# 2. Train and tune the classifier (with cross-validation and all advanced features)
#    Adjust --gpu_ids as needed, e.g., "0,1,2,3"
echo "Running advanced LSTM classifier training (with Optuna tuning, multi-GPU, and pseudo-labeling)..."
python advanced_sentiment_classifier.py \
  --gpu_ids "0" \
  --use_pseudo_labeling \
  --use_cross_validation \
  --n_folds 5 \
  --mode tune \
  --n_trials 50 \
  --epochs 70

# 3. After training, generate test predictions from the best model(s)
echo "Generating predictions from ensemble checkpoints..."
python predict_from_checkpoints.py

# 4. Verify final results and output files (including CSV for submission)
echo "Checking final results (accuracy, files, submission format)..."
python check_final_results.py

echo "Pipeline completed."
