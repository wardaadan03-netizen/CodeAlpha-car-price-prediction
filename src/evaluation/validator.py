# src/evaluation/validator.py (Fixed - Added generate_report)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import logging

logger = logging.getLogger(__name__)

class ModelValidator:
    """Advanced validation with business KPIs"""
    
    def __init__(self, y_true, y_pred):
        self.y_true = y_true
        self.y_pred = y_pred
        self.errors = y_true - y_pred
        
    def calculate_all_metrics(self):
        """Compute comprehensive metrics"""
        
        metrics = {
            'MAE': mean_absolute_error(self.y_true, self.y_pred),
            'MSE': mean_squared_error(self.y_true, self.y_pred),
            'RMSE': np.sqrt(mean_squared_error(self.y_true, self.y_pred)),
            'R2': r2_score(self.y_true, self.y_pred),
            'MAPE': np.mean(np.abs((self.y_true - self.y_pred) / self.y_true)) * 100,
            'MedAE': np.median(np.abs(self.errors)),
            'Max_Error': np.max(np.abs(self.errors)),
        }
        
        # Accuracy within thresholds
        thresholds = [0.05, 0.10, 0.15, 0.20]
        for thresh in thresholds:
            within_thresh = np.mean(np.abs(self.errors / self.y_true) < thresh) * 100
            metrics[f'Accuracy_Within_{int(thresh*100)}%'] = within_thresh
        
        return metrics
    
    def plot_diagnostics(self, save_path=None):
        """Create comprehensive diagnostic plots"""
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 1. Actual vs Predicted
        axes[0, 0].scatter(self.y_true, self.y_pred, alpha=0.5)
        axes[0, 0].plot([self.y_true.min(), self.y_true.max()], 
                        [self.y_true.min(), self.y_true.max()], 'r--', lw=2)
        axes[0, 0].set_xlabel('Actual Price')
        axes[0, 0].set_ylabel('Predicted Price')
        axes[0, 0].set_title('Actual vs Predicted')
        
        # 2. Residuals distribution
        axes[0, 1].hist(self.errors, bins=30, edgecolor='black', alpha=0.7)
        axes[0, 1].axvline(x=0, color='r', linestyle='--')
        axes[0, 1].set_xlabel('Residuals')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Residual Distribution')
        
        # 3. Residuals vs Predicted
        axes[1, 0].scatter(self.y_pred, self.errors, alpha=0.5)
        axes[1, 0].axhline(y=0, color='r', linestyle='--')
        axes[1, 0].set_xlabel('Predicted Price')
        axes[1, 0].set_ylabel('Residuals')
        axes[1, 0].set_title('Residuals vs Predicted')
        
        # 4. Error distribution
        axes[1, 1].boxplot(self.errors)
        axes[1, 1].set_ylabel('Residuals')
        axes[1, 1].set_title('Error Distribution')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Diagnostic plots saved to {save_path}")
        plt.show()
        
    def generate_report(self):
        """Generate HTML report with all metrics"""
        metrics = self.calculate_all_metrics()
        
        # Calculate business metrics
        avg_error = np.mean(np.abs(self.errors))
        avg_price = np.mean(self.y_true)
        
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Model Validation Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                h1 {{ color: #2c3e50; }}
                h2 {{ color: #34495e; margin-top: 30px; }}
                table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
                th {{ background-color: #2c3e50; color: white; }}
                tr:nth-child(even) {{ background-color: #f2f2f2; }}
                .metric-value {{ font-weight: bold; color: #27ae60; }}
                .summary {{ background-color: #ecf0f1; padding: 20px; border-radius: 5px; margin: 20px 0; }}
            </style>
        </head>
        <body>
            <h1> Car Price Prediction Model - Validation Report</h1>
            
            <div class="summary">
                <h3>Executive Summary</h3>
                <p>The model explains <strong>{metrics.get('R2', 0)*100:.1f}%</strong> of price variance with an average error of <strong>₹{metrics.get('MAE', 0):.2f} Lakhs</strong>.</p>
                <p>Predictions are within 10% of actual prices <strong>{metrics.get('Accuracy_Within_10%', 0):.1f}%</strong> of the time.</p>
            </div>
            
            <h2> Core Performance Metrics</h2>
            <table>
                <tr><th>Metric</th><th>Value</th><th>Interpretation</th></tr>
                <tr><td>R² Score</td><td class="metric-value">{metrics.get('R2', 0):.4f}</td><td>Higher is better (max 1.0)</td></tr>
                <tr><td>MAE</td><td class="metric-value">₹{metrics.get('MAE', 0):.4f} Lakhs</td><td>Average prediction error</td></tr>
                <tr><td>RMSE</td><td class="metric-value">₹{metrics.get('RMSE', 0):.4f} Lakhs</td><td>Standard deviation of errors</td></tr>
                <tr><td>MAPE</td><td class="metric-value">{metrics.get('MAPE', 0):.2f}%</td><td>Mean absolute percentage error</td></tr>
                <tr><td>Median AE</td><td class="metric-value">₹{metrics.get('MedAE', 0):.4f} Lakhs</td><td>Median absolute error</td></tr>
            </table>
            
            <h2> Accuracy Distribution</h2>
            <table>
                <tr><th>Threshold</th><th>Accuracy</th></tr>
                <tr><td>Within 5%</td><td>{metrics.get('Accuracy_Within_5%', 0):.1f}%</td></tr>
                <tr><td>Within 10%</td><td>{metrics.get('Accuracy_Within_10%', 0):.1f}%</td></tr>
                <tr><td>Within 15%</td><td>{metrics.get('Accuracy_Within_15%', 0):.1f}%</td></tr>
                <tr><td>Within 20%</td><td>{metrics.get('Accuracy_Within_20%', 0):.1f}%</td></tr>
            </table>
            
            <h2> Error Statistics</h2>
            <table>
                <tr><td>Mean Error (Bias)</td><td>₹{np.mean(self.errors):.4f} Lakhs</td></tr>
                <tr><td>Max Error</td><td>₹{metrics.get('Max_Error', 0):.4f} Lakhs</td></tr>
                <tr><td>Error Std Dev</td><td>₹{np.std(self.errors):.4f} Lakhs</td></tr>
            </table>
            
            <p style="margin-top: 50px; color: #7f8c8d; text-align: center;">
                Report generated by Car Price Prediction System
            </p>
        </body>
        </html>
        """
        
        return html