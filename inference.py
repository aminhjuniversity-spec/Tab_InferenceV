"""
Inference Script for Table2Image Model (run_vif.py)
This script loads the trained model and makes predictions on new data
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import argparse
import joblib
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

# ==================== Model Definitions (Same as run_vif.py) ====================
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


class SimpleMLP(nn.Module):
    def __init__(self, n_cont_features, tab_latent_size, num_classes):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(n_cont_features, tab_latent_size)
        self.fc2 = nn.Linear(tab_latent_size, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        tab_latent = self.relu(self.fc1(x))
        x = self.fc2(tab_latent)
        return tab_latent, torch.sigmoid(x)


def calculate_vif(df):
    df = pd.DataFrame(df)
    vif_data = pd.DataFrame()
    vif_data["feature"] = df.columns
    vif_data["VIF"] = [variance_inflation_factor(df.values, i) for i in range(df.shape[1])]
    return vif_data


class VIFInitialization(nn.Module):
    def __init__(self, input_dim, vif_values):
        super(VIFInitialization, self).__init__()
        self.input_dim = input_dim
        self.vif_values = vif_values
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(input_dim, input_dim + 4)
        self.fc2 = nn.Linear(input_dim + 4, input_dim)
        self.initialize_weights()

    def initialize_weights(self):
        with torch.no_grad():
            vif_tensor = torch.tensor(self.vif_values, dtype=torch.float32)
            inv_vif = 1 / vif_tensor
            for i in range(self.input_dim):
                self.fc1.weight.data[i, :] = inv_vif[i] / (self.input_dim + 4)
            nn.init.xavier_uniform_(self.fc2.weight)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return x


class CVAEWithTabEmbedding(nn.Module):
    def __init__(self, tab_latent_size=8, latent_size=8, n_cont_features=8, num_classes=2):
        super(CVAEWithTabEmbedding, self).__init__()
        
        self.n_cont_features = n_cont_features
        self.num_classes = num_classes
        self.tab_latent_size = tab_latent_size
        
        self.mlp = SimpleMLP(n_cont_features, tab_latent_size, num_classes)
        
        self.encoder = nn.Sequential(
            nn.Linear(28*28 + tab_latent_size + n_cont_features, 128),
            nn.ReLU(),
            nn.Linear(128, latent_size)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(latent_size + tab_latent_size + n_cont_features, 128),
            nn.ReLU(),
            nn.Linear(128, 28*28),
            nn.Sigmoid()
        )
        
        self.final_classifier = SimpleCNN(num_classes=num_classes)

    def encode(self, x, tab_embedding, vif_embedding):
        return self.encoder(torch.cat([x, tab_embedding, vif_embedding], dim=1))
    
    def decode(self, z, tab_embedding, vif_embedding):
        return self.decoder(torch.cat([z, tab_embedding, vif_embedding], dim=1))
    
    def forward(self, x, tab_data):
        vif_df = calculate_vif(tab_data.detach().cpu().numpy())
        vif_values = vif_df['VIF'].values
        input_dim = tab_data.shape[1]
        vif_model = VIFInitialization(input_dim, vif_values).to(tab_data.device)
        vif_embedding = vif_model(tab_data)
        
        tab_embedding, tab_pred = self.mlp(tab_data)
        z = self.encode(x, tab_embedding, vif_embedding)
        recon_x = self.decode(z, tab_embedding, vif_embedding)
        img_pred = self.final_classifier(recon_x.view(-1, 1, 28, 28))
        return recon_x, tab_pred, img_pred


# ==================== Inference Functions ====================
def load_model(checkpoint_path, config, device):
    """Load the trained model from checkpoint"""
    print(f"Loading model from: {checkpoint_path}")
    
    # Create model architecture
    model = CVAEWithTabEmbedding(
        tab_latent_size=config['tab_latent_size'],
        latent_size=8,
        n_cont_features=config['n_cont_features'],
        num_classes=config['num_classes']
    ).to(device)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✓ Model loaded successfully!")
    print(f"  Best accuracy: {checkpoint.get('best_accuracy', 'N/A'):.2f}%")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    
    return model


def preprocess_data(csv_path, scaler, config):
    """Load and preprocess data for inference"""
    print(f"Loading data from: {csv_path}")
    
    df = pd.read_csv(csv_path)
    
    # Find target column
    target_col = next((col for col in df.columns if col in config['target_col_candidates']), None)
    
    # Extract features and labels
    if target_col is None or target_col not in df.columns:
        # No target column - pure inference
        X = df.values
        y = None
    else:
        y = df[target_col].values
        X = df.drop(target_col, axis=1).values
        
        # Map labels using the same mapping as training
        value_map = config['value_map']
        y = np.array([value_map.get(val, val) for val in y])
    
    # Scale features
    X_scaled = scaler.transform(X)
    
    print(f"✓ Data loaded: {X_scaled.shape[0]} samples, {X_scaled.shape[1]} features")
    
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long) if y is not None else None
    
    return X_tensor, y_tensor


def run_inference(model, data, device, batch_size=64):
    """Run inference on data"""
    print("Running inference...")
    
    model.eval()
    data = data.to(device)
    
    all_img_preds = []
    all_img_probs = []
    all_tab_preds = []
    all_tab_probs = []
    
    with torch.no_grad():
        num_samples = data.shape[0]
        for i in range(0, num_samples, batch_size):
            batch = data[i:i+batch_size]
            
            # Generate random input for CVAE
            random_input = torch.randn(batch.shape[0], 28*28).to(device)
            
            # Forward pass
            recon_x, tab_pred, img_pred = model(random_input, batch)
            
            # Process predictions
            tab_pred = tab_pred.squeeze(-1)
            img_pred = img_pred.squeeze(-1)
            
            # Image predictions
            if img_pred.dim() == 1:
                img_predicted = (img_pred > 0.5).long()
                img_probs = img_pred
            else:
                img_predicted = torch.argmax(img_pred, dim=1)
                img_probs = F.softmax(img_pred, dim=1)
            
            # Tabular predictions
            if tab_pred.dim() == 1:
                tab_predicted = (tab_pred > 0.5).long()
                tab_probs = tab_pred
            else:
                tab_predicted = torch.argmax(tab_pred, dim=1)
                tab_probs = F.softmax(tab_pred, dim=1)
            
            all_img_preds.append(img_predicted.cpu().numpy())
            all_img_probs.append(img_probs.cpu().numpy())
            all_tab_preds.append(tab_predicted.cpu().numpy())
            all_tab_probs.append(tab_probs.cpu().numpy())
    
    # Concatenate results
    results = {
        'image_predictions': np.concatenate(all_img_preds),
        'image_probabilities': np.concatenate(all_img_probs),
        'tabular_predictions': np.concatenate(all_tab_preds),
        'tabular_probabilities': np.concatenate(all_tab_probs)
    }
    
    print(f"✓ Inference complete: {len(results['image_predictions'])} predictions")
    
    return results


def evaluate(predictions, true_labels, config):
    """Evaluate predictions if labels are available"""
    if true_labels is None:
        print("No labels provided - skipping evaluation")
        return None
    
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    img_preds = predictions['image_predictions']
    tab_preds = predictions['tabular_predictions']
    true_labels_np = true_labels.numpy()
    
    # Image classification metrics
    img_acc = accuracy_score(true_labels_np, img_preds)
    print(f"\nImage Classification Accuracy: {img_acc*100:.2f}%")
    print("\nImage Classification Report:")
    print(classification_report(true_labels_np, img_preds))
    
    # Tabular classification metrics
    tab_acc = accuracy_score(true_labels_np, tab_preds)
    print(f"\nTabular Classification Accuracy: {tab_acc*100:.2f}%")
    print("\nTabular Classification Report:")
    print(classification_report(true_labels_np, tab_preds))
    
    # AUC if multi-class
    try:
        img_probs = predictions['image_probabilities']
        if len(img_probs.shape) > 1 and img_probs.shape[1] > 1:
            img_auc = roc_auc_score(true_labels_np, img_probs, multi_class='ovr', average='macro')
            print(f"\nImage AUC: {img_auc:.4f}")
    except:
        pass
    
    return {'image_accuracy': img_acc, 'tabular_accuracy': tab_acc}


def save_predictions(predictions, output_path, config):
    """Save predictions to CSV"""
    print(f"\nSaving predictions to: {output_path}")
    
    # Reverse label mapping
    reverse_map = {v: k for k, v in config['value_map'].items()}
    
    img_preds_original = [reverse_map.get(p, p) for p in predictions['image_predictions']]
    tab_preds_original = [reverse_map.get(p, p) for p in predictions['tabular_predictions']]
    
    # Create dataframe
    df = pd.DataFrame({
        'image_prediction': img_preds_original,
        'tabular_prediction': tab_preds_original,
    })
    
    # Add probabilities
    img_probs = predictions['image_probabilities']
    if len(img_probs.shape) > 1 and img_probs.shape[1] > 1:
        for i in range(img_probs.shape[1]):
            df[f'image_prob_class_{i}'] = img_probs[:, i]
    else:
        df['image_probability'] = img_probs
    
    tab_probs = predictions['tabular_probabilities']
    if len(tab_probs.shape) > 1 and tab_probs.shape[1] > 1:
        for i in range(tab_probs.shape[1]):
            df[f'tabular_prob_class_{i}'] = tab_probs[:, i]
    else:
        df['tabular_probability'] = tab_probs
    
    df.to_csv(output_path, index=False)
    print(f"✓ Predictions saved!")


# ==================== Main ====================
def main():
    parser = argparse.ArgumentParser(description="Inference for Table2Image (run_vif.py)")
    parser.add_argument('--model_path', required=True, help='Path to model checkpoint (.pt)')
    parser.add_argument('--csv', required=True, help='Path to input CSV')
    parser.add_argument('--scaler_path', required=True, help='Path to scaler (.pkl)')
    parser.add_argument('--config_path', required=True, help='Path to config (.pkl)')
    parser.add_argument('--output', default='predictions.csv', help='Output CSV path')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    
    args = parser.parse_args()
    
    # Setup device
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'
    
    print("\n" + "="*60)
    print("TABLE2IMAGE INFERENCE")
    print("="*60 + "\n")
    
    # Load config and scaler
    print("Loading configuration and scaler...")
    config = joblib.load(args.config_path)
    scaler = joblib.load(args.scaler_path)
    print(f"✓ Config loaded: {config['n_cont_features']} features, {config['num_classes']} classes")
    
    # Load model
    model = load_model(args.model_path, config, device)
    
    # Load and preprocess data
    data, labels = preprocess_data(args.csv, scaler, config)
    
    # Run inference
    predictions = run_inference(model, data, device, args.batch_size)
    
    # Evaluate if labels available
    if labels is not None:
        evaluate(predictions, labels, config)
    
    # Save predictions
    save_predictions(predictions, args.output, config)
    
    print("\n" + "="*60)
    print("INFERENCE COMPLETE!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()