"""
Customer Segmentation using K-Means Clustering
Segments customers based on behavior and demographics
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CustomerSegmentation:
    """Customer segmentation using K-Means clustering"""
    
    def __init__(self, n_clusters: int = 5):
        self.n_clusters = n_clusters
        self.model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=2)
        self.feature_names = []
        
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for clustering"""
        features = df.copy()
        
        # Calculate RFM metrics if not present
        if 'recency' not in features.columns:
            features['recency'] = (pd.Timestamp.now() - features['last_purchase_date']).dt.days
        
        if 'frequency' not in features.columns:
            features['frequency'] = features['total_orders']
        
        if 'monetary' not in features.columns:
            features['monetary'] = features['total_spent']
        
        # Select features for clustering
        feature_cols = ['recency', 'frequency', 'monetary', 'avg_order_value']
        
        # Add additional features if available
        optional_features = ['days_since_registration', 'product_categories_purchased', 
                           'avg_days_between_orders', 'return_rate']
        
        for feat in optional_features:
            if feat in features.columns:
                feature_cols.append(feat)
        
        self.feature_names = feature_cols
        return features[feature_cols]
    
    def fit(self, df: pd.DataFrame) -> 'CustomerSegmentation':
        """Fit the clustering model"""
        logger.info(f"Fitting K-Means with {self.n_clusters} clusters")
        
        # Prepare features
        X = self.prepare_features(df)
        
        # Handle missing values
        X = X.fillna(X.median())
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Fit model
        self.model.fit(X_scaled)
        
        logger.info("Model fitted successfully")
        return self
    
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict cluster labels"""
        X = self.prepare_features(df)
        X = X.fillna(X.median())
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def get_cluster_profiles(self, df: pd.DataFrame) -> pd.DataFrame:
        """Get statistical profiles of each cluster"""
        df_copy = df.copy()
        df_copy['cluster'] = self.predict(df)
        
        # Calculate cluster statistics
        profiles = df_copy.groupby('cluster')[self.feature_names].agg([
            'mean', 'median', 'std', 'min', 'max'
        ]).round(2)
        
        # Add cluster sizes
        cluster_sizes = df_copy['cluster'].value_counts().sort_index()
        
        return profiles, cluster_sizes
    
    def assign_segment_names(self, df: pd.DataFrame) -> Dict[int, str]:
        """Assign meaningful names to clusters based on characteristics"""
        df_copy = df.copy()
        df_copy['cluster'] = self.predict(df)
        
        # Calculate cluster means
        cluster_means = df_copy.groupby('cluster')[['recency', 'frequency', 'monetary']].mean()
        
        segment_names = {}
        for cluster_id in range(self.n_clusters):
            recency = cluster_means.loc[cluster_id, 'recency']
            frequency = cluster_means.loc[cluster_id, 'frequency']
            monetary = cluster_means.loc[cluster_id, 'monetary']
            
            # Assign names based on RFM characteristics
            if recency < 30 and frequency > 10 and monetary > 1000:
                segment_names[cluster_id] = "Champions"
            elif recency < 60 and frequency > 5:
                segment_names[cluster_id] = "Loyal Customers"
            elif recency < 30 and frequency <= 3:
                segment_names[cluster_id] = "New Customers"
            elif recency > 180 and frequency > 5:
                segment_names[cluster_id] = "At Risk"
            elif recency > 365:
                segment_names[cluster_id] = "Lost"
            elif monetary > 500:
                segment_names[cluster_id] = "High Value"
            else:
                segment_names[cluster_id] = f"Segment {cluster_id}"
        
        return segment_names
    
    def visualize_clusters(self, df: pd.DataFrame, save_path: str = None):
        """Visualize clusters using PCA"""
        X = self.prepare_features(df)
        X = X.fillna(X.median())
        X_scaled = self.scaler.transform(X)
        
        # Apply PCA
        X_pca = self.pca.fit_transform(X_scaled)
        
        # Get cluster labels
        labels = self.model.predict(X_scaled)
        
        # Create visualization
        plt.figure(figsize=(12, 8))
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, 
                            cmap='viridis', alpha=0.6, s=50)
        plt.colorbar(scatter, label='Cluster')
        plt.xlabel('First Principal Component')
        plt.ylabel('Second Principal Component')
        plt.title('Customer Segments Visualization')
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def get_segment_recommendations(self, segment_name: str) -> List[str]:
        """Get marketing recommendations for each segment"""
        recommendations = {
            "Champions": [
                "Reward with exclusive offers",
                "Early access to new products",
                "VIP customer service",
                "Referral program incentives"
            ],
            "Loyal Customers": [
                "Loyalty program benefits",
                "Personalized recommendations",
                "Special discounts",
                "Engagement campaigns"
            ],
            "New Customers": [
                "Welcome series emails",
                "Onboarding tutorials",
                "First purchase incentives",
                "Product education"
            ],
            "At Risk": [
                "Win-back campaigns",
                "Special reactivation offers",
                "Feedback surveys",
                "Personalized outreach"
            ],
            "Lost": [
                "Aggressive win-back offers",
                "Survey for feedback",
                "New product announcements",
                "Reactivation campaigns"
            ],
            "High Value": [
                "Premium service",
                "Exclusive products",
                "Personal account manager",
                "VIP events"
            ]
        }
        
        return recommendations.get(segment_name, ["Standard marketing campaigns"])
    
    def save_model(self, filepath: str):
        """Save the trained model"""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'pca': self.pca,
            'feature_names': self.feature_names,
            'n_clusters': self.n_clusters
        }
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'CustomerSegmentation':
        """Load a trained model"""
        model_data = joblib.load(filepath)
        
        instance = cls(n_clusters=model_data['n_clusters'])
        instance.model = model_data['model']
        instance.scaler = model_data['scaler']
        instance.pca = model_data['pca']
        instance.feature_names = model_data['feature_names']
        
        logger.info(f"Model loaded from {filepath}")
        return instance


def find_optimal_clusters(df: pd.DataFrame, max_clusters: int = 10) -> int:
    """Find optimal number of clusters using elbow method"""
    X = df[['recency', 'frequency', 'monetary']].fillna(df.median())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    inertias = []
    K_range = range(2, max_clusters + 1)
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
    
    # Simple elbow detection (look for biggest drop)
    diffs = np.diff(inertias)
    optimal_k = np.argmin(diffs) + 2
    
    logger.info(f"Optimal number of clusters: {optimal_k}")
    return optimal_k


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    
    # Generate sample data
    n_customers = 1000
    sample_data = pd.DataFrame({
        'customer_id': range(n_customers),
        'recency': np.random.randint(1, 365, n_customers),
        'frequency': np.random.randint(1, 50, n_customers),
        'monetary': np.random.uniform(10, 5000, n_customers),
        'avg_order_value': np.random.uniform(20, 500, n_customers),
        'total_orders': np.random.randint(1, 50, n_customers),
        'total_spent': np.random.uniform(10, 5000, n_customers),
        'last_purchase_date': pd.Timestamp.now() - pd.to_timedelta(np.random.randint(1, 365, n_customers), unit='D')
    })
    
    print("="*60)
    print("CUSTOMER SEGMENTATION")
    print("="*60)
    
    # Find optimal clusters
    optimal_k = find_optimal_clusters(sample_data)
    print(f"\nOptimal number of clusters: {optimal_k}")
    
    # Train model
    segmentation = CustomerSegmentation(n_clusters=optimal_k)
    segmentation.fit(sample_data)
    
    # Get cluster profiles
    profiles, sizes = segmentation.get_cluster_profiles(sample_data)
    print(f"\nCluster Sizes:\n{sizes}")
    
    # Assign segment names
    segment_names = segmentation.assign_segment_names(sample_data)
    print(f"\nSegment Names:")
    for cluster_id, name in segment_names.items():
        print(f"  Cluster {cluster_id}: {name} ({sizes[cluster_id]} customers)")
    
    # Get recommendations
    print(f"\nMarketing Recommendations:")
    for cluster_id, name in segment_names.items():
        print(f"\n{name}:")
        recommendations = segmentation.get_segment_recommendations(name)
        for rec in recommendations:
            print(f"  - {rec}")
    
    # Save model
    segmentation.save_model('customer_segmentation_model.pkl')
    print(f"\nModel saved successfully")
