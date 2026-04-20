import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_synthetic_data(n_samples=10000, fraud_rate=0.05):
    """
    Generates synthetic click data with realistic fraud patterns.
    """
    np.random.seed(42)
    
    # Basic IDs
    ips = np.random.randint(1, 2000, n_samples)
    apps = np.random.randint(1, 100, n_samples)
    devices = np.random.randint(1, 50, n_samples)
    os_vers = np.random.randint(1, 30, n_samples)
    channels = np.random.randint(1, 200, n_samples)
    
    # Timestamps (within a 24h period)
    start_time = datetime(2026, 4, 17, 0, 0, 0)
    click_times = [start_time + timedelta(seconds=np.random.randint(0, 86400)) for _ in range(n_samples)]
    
    df = pd.DataFrame({
        'ip': ips,
        'app': apps,
        'device': devices,
        'os': os_vers,
        'channel': channels,
        'click_time': click_times,
    })
    
    df = df.sort_values('click_time').reset_index(drop=True)
    df['is_attributed'] = 0
    
    # Pattern 1: High Velocity "Click Farms" (IP-based)
    fraud_ips = np.random.choice(np.unique(ips), size=int(len(np.unique(ips)) * 0.03), replace=False)
    df.loc[df['ip'].isin(fraud_ips), 'is_attributed'] = 1
    
    # Pattern 2: IP-App Hotspots (Suspicious concentration)
    for _ in range(10):
        target_ip = np.random.choice(np.unique(ips))
        target_app = np.random.choice(np.unique(apps))
        # Add 50-100 clicks from this IP to this App in a 10 min window
        base_time = start_time + timedelta(seconds=np.random.randint(0, 80000))
        extra_clicks = []
        for i in range(np.random.randint(50, 100)):
            extra_clicks.append({
                'ip': target_ip, 'app': target_app, 'device': 1, 'os': 1, 
                'channel': 1, 'click_time': base_time + timedelta(seconds=i * 2),
                'is_attributed': 1
            })
        df = pd.concat([df, pd.DataFrame(extra_clicks)], ignore_index=True)

    # Pattern 3: Nighttime Fraud (Clicks between 1 AM and 4 AM are more likely fraud)
    df['hour'] = df['click_time'].dt.hour
    night_mask = (df['hour'] >= 1) & (df['hour'] <= 4)
    # 20% of night clicks are fraud
    night_indices = df[night_mask].index
    if len(night_indices) > 0:
        night_fraud = np.random.choice(night_indices, size=int(len(night_indices) * 0.20), replace=False)
        df.loc[night_fraud, 'is_attributed'] = 1

    # Inject high velocity timestamps for fraud IPs
    for f_ip in fraud_ips:
        indices = df[df['ip'] == f_ip].index
        if len(indices) > 5:
            base_time = df.loc[indices[0], 'click_time']
            for i, idx in enumerate(indices):
                df.loc[idx, 'click_time'] = base_time + timedelta(seconds=i * 1) 

    # Random noise (very small amount)
    random_noise = np.random.choice(df.index, size=int(len(df) * 0.01), replace=False)
    df.loc[random_noise, 'is_attributed'] = 1

    df = df.sort_values('click_time').reset_index(drop=True)
    # Ensure is_attributed is at the end
    cols = [c for c in df.columns if c != 'is_attributed'] + ['is_attributed']
    return df[cols]

if __name__ == "__main__":
    df = generate_synthetic_data()
    df.to_csv('click_fraud.csv', index=False)
    print(f"Generated synthetic dataset with {len(df)} rows.")
    print(f"Fraud distribution:\n{df['is_attributed'].value_counts(normalize=True)}")
