import os
import glob
import torch
import pandas as pd
from torch.utils.data import DataLoader

# Import utilities from the main classifier script
from advanced_sentiment_classifier import (
    AdvancedConfig,
    AdvancedPreprocess,
    SentimentDataset,
    ensemble_predict,
    load_testing_data_csv,
)


def main():
    # Build config
    config = AdvancedConfig()
    config.batch_size = 64
    config.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data_path = '.'
    config.data_path = data_path

    # Choose an existing Word2Vec model
    w2v_candidates = [
        os.path.join(data_path, 'w2v_optimized.model'),
        os.path.join(data_path, 'w2v_improved.model'),
        os.path.join(data_path, 'w2v_advanced.model'),
    ]
    w2v_path = None
    for p in w2v_candidates:
        if os.path.exists(p):
            w2v_path = p
            break
    if w2v_path is None:
        raise FileNotFoundError('No Word2Vec model found (expected one of w2v_optimized.model, w2v_improved.model, w2v_advanced.model)')

    print(f"Using Word2Vec: {w2v_path}")

    # Load test data
    test_x = load_testing_data_csv(os.path.join(data_path, 'test.csv'))

    # Preprocess with the same embedding vocab
    preprocess = AdvancedPreprocess(test_x, config.sen_len, w2v_path)
    embedding = preprocess.make_embedding(load=True)

    test_x_tensor = preprocess.sentence_word2idx()
    test_dataset = SentimentDataset(test_x_tensor)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

    # Collect model checkpoints
    model_paths = sorted(glob.glob(os.path.join(data_path, 'best_model_fold*.pt')))
    if not model_paths:
        raise FileNotFoundError('No checkpoints found: best_model_fold*.pt')

    print(f"Found {len(model_paths)} checkpoints: {model_paths}")

    # Generate ensemble predictions
    preds, probs = ensemble_predict(config, test_loader, model_paths, preprocess)

    # Save CSV
    submission = pd.DataFrame({'id': range(len(preds)), 'label': preds})
    out_path = os.path.join(data_path, 'advanced_predictions.csv')
    submission.to_csv(out_path, index=False)
    print(f"Saved predictions to: {out_path}")


if __name__ == '__main__':
    main()
