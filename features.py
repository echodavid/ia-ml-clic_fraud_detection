import pandas as pd
import numpy as np

def engineer_features(df):
    """
    Creates derived features from raw click data.
    """
    df = df.copy()
    df['click_time'] = pd.to_datetime(df['click_time'])
    
    # 1. IP Repetitions (cumulative count)
    df['ip_repetitions'] = df.groupby('ip').cumcount()
    
    # 2. Time Between Clicks (seconds)
    df['prev_click_time'] = df.groupby('ip')['click_time'].shift(1)
    df['time_between_clicks'] = (df['click_time'] - df['prev_click_time']).dt.total_seconds().fillna(999999)
    
    # 3. Click Velocity (rolling windows)
    df = df.sort_values(['ip', 'click_time']).reset_index(drop=True)
    
    # Rolling count per IP (1 min)
    df['click_velocity_1m'] = (
        df.groupby('ip')
        .rolling('1min', on='click_time')['os']
        .count()
        .values
    )
    
    # Rolling count per IP (5 min)
    df['click_velocity_5m'] = (
        df.groupby('ip')
        .rolling('5min', on='click_time')['os']
        .count()
        .values
    )
    
    # 4. Interaction Counts (Group by combinations)
    # How many times this IP has clicked this App
    df['ip_app_count'] = df.groupby(['ip', 'app']).cumcount()
    # How many times this IP has clicked this Channel
    df['ip_channel_count'] = df.groupby(['ip', 'channel']).cumcount()
    
    # 5. Unique counts (How diverse is the behavior?)
    # How many unique apps has this IP clicked?
    df['ip_unique_apps'] = df.groupby('ip')['app'].transform('nunique')
    # How many unique channels has this IP clicked?
    df['ip_unique_channels'] = df.groupby('ip')['channel'].transform('nunique')
    
    # 6. Device Fingerprint
    df['device_fingerprint'] = (df['device'].astype(str) + "_" + 
                                df['os'].astype(str) + "_" + 
                                df['app'].astype(str))
    df['device_fingerprint_id'] = pd.factorize(df['device_fingerprint'])[0]
    
    # 7. Temporal features
    df['hour'] = df['click_time'].dt.hour
    df['minute'] = df['click_time'].dt.minute
    
    # Cleanup
    drops = ['prev_click_time', 'device_fingerprint', 'click_time']
    df = df.drop(columns=[col for col in drops if col in df.columns])
    
    return df

if __name__ == "__main__":
    test_df = pd.read_csv('click_fraud.csv')
    feat_df = engineer_features(test_df)
    print("Features engineered successfully.")
    print(f"New features shape: {feat_df.shape}")
    print(feat_df.head())
    feat_df.to_csv('features_processed.csv', index=False)
